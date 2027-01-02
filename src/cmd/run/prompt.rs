//! The interactive prompt: line editing, `"""` blocks and `/` commands.

use rustyline::error::ReadlineError;
use rustyline::history::MemHistory;
use rustyline::validate::{ValidationContext, ValidationResult, Validator};
use rustyline::{Cmd, Config, Editor, KeyCode, KeyEvent, Modifiers};

use super::history::History;
use super::settings::split_word;
use super::Turns;

const HELP: &str = r#"  /set system TEXT           Set the system message
  /set think VALUE           true, false, a variant (see llmman show) or default
  /set parameter NAME VALUE  Set an option of the request, such as temperature
  /set format json|SCHEMA    Set the format of the replies
  /set verbose true|false    Print the timings of each reply
  /show                      Show the model and the settings
  /clear                     Forget the conversation
  /bye                       Leave (also /exit, Ctrl-D)
  /help                      This list (also /?)

Without a value, /set system, parameter NAME and format go back to the default.
A message that starts with / goes out as such if its first word has a second /,
as in /etc/hosts, or if you type a space first.
Ctrl-J starts a new line, """ starts and ends a text of several lines."#;

/// Reads messages and commands until the user leaves.
pub(super) fn run(model: &str, turns: &mut dyn Turns) -> anyhow::Result<()> {
    let config = Config::builder().max_history_size(1000)?.build();
    let entries = MemHistory::with_config(&config);
    let mut editor = Editor::with_history(config, entries)?;
    editor.set_helper(Some(Blocks));
    editor.bind_sequence(KeyEvent::ctrl('J'), Cmd::Newline);
    let tab = KeyEvent(KeyCode::Tab, Modifiers::NONE);
    editor.bind_sequence(tab, Cmd::SelfInsert(1, '\t'));
    let mut history = History::open();
    for input in history.load() {
        editor.add_history_entry(input)?;
    }

    loop {
        let input = match editor.readline("> ") {
            Ok(input) => input,
            Err(ReadlineError::Interrupted) => continue,
            Err(ReadlineError::Eof) => return Ok(()),
            Err(e) => return Err(e.into()),
        };
        // False for the entry before it over again.
        if !input.trim().is_empty() && editor.add_history_entry(input.as_str())? {
            history.add(&input);
        }
        let result = match parse(&input, turns.multimodal()) {
            Input::Nothing => Ok(()),
            Input::Message(text) => {
                #[cfg(unix)]
                let _reply = TypeAhead::keep();
                turns.submit(text.to_string())
            }
            Input::Command("/bye" | "/exit", "") => return Ok(()),
            Input::Command(name, args) => command(name, args, model, turns),
        };
        // A setting or a question that is refused does not end the session.
        if let Err(e) = result {
            eprintln!("error: {e:#}");
        }
    }
}

fn command(name: &str, args: &str, model: &str, turns: &mut dyn Turns) -> anyhow::Result<()> {
    match (name, args) {
        ("/help" | "/?", "") => eprintln!("{HELP}"),
        ("/clear", "") => turns.clear(),
        ("/show", "") => {
            let settings = turns.settings().map(|settings| settings.show());
            eprint!("  model      {model}\n{}", settings.unwrap_or_default());
        }
        ("/set", args) => {
            let Some(settings) = turns.settings() else {
                anyhow::bail!("{model} has no settings");
            };
            settings.set(args)?;
            eprint!("{}", settings.show());
        }
        ("/bye" | "/exit" | "/help" | "/?" | "/clear" | "/show", _) => {
            anyhow::bail!("{name} takes no argument")
        }
        _ => anyhow::bail!(
            "unknown command {name}; see /help. To send it as a message, type a space first"
        ),
    }
    Ok(())
}

/// One input, as the loop takes it.
#[derive(Debug, PartialEq)]
enum Input<'a> {
    Nothing,
    Message(&'a str),
    /// A name with its `/`, and what follows.
    Command(&'a str, &'a str),
}

/// A command starts with `/` in the first column. A first word with another
/// `/` is a path, and so is the name of a file to attach.
fn parse(input: &str, multimodal: bool) -> Input<'_> {
    if let Some(name) = input.strip_prefix('/') {
        let (word, args) = split_word(input);
        let attached = multimodal
            && super::extract_file_names(input)
                .iter()
                .any(|file| file.starts_with(word));
        let path = name.split_whitespace().next().unwrap_or("").contains('/');
        if !attached && !path {
            return Input::Command(word, args);
        }
    }
    let text = match block(input) {
        Some((text, _)) => text.trim_end_matches('\n'),
        None => input,
    };
    if text.trim().is_empty() {
        return Input::Nothing;
    }
    Input::Message(text)
}

/// What a `"""` block holds so far, and whether it is closed.
fn block(input: &str) -> Option<(&str, bool)> {
    const QUOTES: &str = "\"\"\"";
    let text = input.trim_start().strip_prefix(QUOTES)?;
    Some(match text.strip_suffix(QUOTES) {
        Some(text) => (text, true),
        None => (text, false),
    })
}

/// Makes Enter go on to a new line while a `"""` block is open.
struct Blocks;

impl Validator for Blocks {
    fn validate(&self, ctx: &mut ValidationContext) -> rustyline::Result<ValidationResult> {
        Ok(match block(ctx.input()) {
            Some((_, false)) => ValidationResult::Incomplete,
            _ => ValidationResult::Valid(None),
        })
    }
}
impl rustyline::Helper for Blocks {}
impl rustyline::highlight::Highlighter for Blocks {}
impl rustyline::hint::Hinter for Blocks {
    type Hint = String;

    /// Gives no hint. Every prompt installs its own handlers, and this is the
    /// first it calls after that, before it reads a key.
    fn hint(&self, _: &str, _: usize, _: &rustyline::Context<'_>) -> Option<String> {
        #[cfg(unix)]
        for signal in [libc::SIGINT, libc::SIGWINCH] {
            crate::signals::use_alt_stack(signal);
        }
        None
    }
}
impl rustyline::completion::Completer for Blocks {
    type Candidate = String;
}

/// Keeps what is typed or pasted during a reply as it was for the next
/// prompt: an Enter must not turn into a Ctrl-J, nor a paste into many
/// lines. Not by line, as the kernel cuts a line at 4 KiB. Unechoed, as the
/// prompt shows it then. Ctrl-C stays a signal.
#[cfg(unix)]
struct TypeAhead(libc::termios);

#[cfg(unix)]
impl TypeAhead {
    fn keep() -> Option<Self> {
        // SAFETY: termios is plain data; `tcgetattr` fills it for a terminal
        // and fails for anything else.
        let mut term: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(libc::STDIN_FILENO, &mut term) } != 0 {
            return None;
        }
        let saved = Self(term);
        term.c_iflag &= !libc::ICRNL;
        term.c_lflag &= !(libc::ECHO | libc::ICANON);
        // SAFETY: what `tcgetattr` returned, less three flags.
        unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &term) };
        bracketed_paste('h');
        Some(saved)
    }
}

#[cfg(unix)]
impl Drop for TypeAhead {
    fn drop(&mut self) {
        bracketed_paste('l');
        // SAFETY: restoring what `tcgetattr` returned.
        unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &self.0) };
    }
}

/// `h` turns it on, `l` off.
#[cfg(unix)]
fn bracketed_paste(mode: char) {
    use std::io::Write as _;
    print!("\x1b[?2004{mode}");
    std::io::stdout().flush().ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slash_in_the_first_column_is_a_command_unless_it_is_a_path() {
        for (input, name, args) in [
            ("/bye", "/bye", ""),
            ("/clear \n", "/clear", ""),
            ("/?", "/?", ""),
            ("/set system Be\nterse", "/set", "system Be\nterse"),
            ("/nonsense a/b", "/nonsense", "a/b"),
            ("/tmp is full", "/tmp", "is full"),
            ("/", "/", ""),
            // Attached only by a model that takes images.
            ("/cat.png what is it?", "/cat.png", "what is it?"),
        ] {
            assert_eq!(parse(input, false), Input::Command(name, args), "{input:?}");
        }
        for input in [
            "/home/x/notes.txt is empty, why?",
            "// a comment",
            " /bye",
            "what does /bye do?",
        ] {
            assert_eq!(parse(input, false), Input::Message(input), "{input:?}");
        }
        let image = "/cat.png what is it?";
        assert_eq!(parse(image, true), Input::Message(image));
        assert_eq!(parse("/dog", true), Input::Command("/dog", ""));
        assert_eq!(parse(" \n", false), Input::Nothing);
    }

    #[test]
    fn a_block_is_sent_without_its_quotes_when_it_is_closed() {
        assert_eq!(block("a \"\"\"b\"\"\""), None);
        assert_eq!(block("\"\"\""), Some(("", false)));
        assert_eq!(block("\"\"\"a\nb \"\"\" c"), Some(("a\nb \"\"\" c", false)));
        assert_eq!(block(" \"\"\"a\nb\"\"\""), Some(("a\nb", true)));

        assert_eq!(parse("\"\"\"/bye\"\"\"", false), Input::Message("/bye"));
        assert_eq!(
            parse("\"\"\"a\n\nb\n\"\"\"", false),
            Input::Message("a\n\nb")
        );
        assert_eq!(parse("\"\"\"\n\"\"\"", false), Input::Nothing);
    }

    /// Prompts on a terminal of its own, so in a process of its own.
    #[cfg(unix)]
    #[test]
    fn the_handlers_of_every_prompt_are_off_gos_stacks() {
        const IN_TERMINAL: &str = "LLMMAN_TEST_IN_TERMINAL";
        if std::env::var_os(IN_TERMINAL).is_some() {
            return prompt_twice_on_a_terminal();
        }
        let (_, module) = module_path!().split_once("::").unwrap();
        let name = format!("{module}::the_handlers_of_every_prompt_are_off_gos_stacks");
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &name, "--nocapture"])
            .env(IN_TERMINAL, "1")
            .env("LLMMAN_NOHISTORY", "1")
            .env("TERM", "xterm")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{}: {stderr}", out.status);
        assert!(stderr.contains("prompted twice"), "{stderr}");
    }

    #[cfg(unix)]
    fn prompt_twice_on_a_terminal() {
        use std::io::Write as _;
        use std::os::fd::FromRawFd as _;
        use std::sync::mpsc;

        const SIGNALS: [libc::c_int; 2] = [libc::SIGINT, libc::SIGWINCH];
        fn actions() -> [(libc::sighandler_t, bool); 2] {
            SIGNALS.map(|signal| {
                let action = crate::signals::tests::action(signal);
                (action.sa_sigaction, action.sa_flags & libc::SA_ONSTACK != 0)
            })
        }

        /// Between two prompts the earlier actions are back.
        struct Between {
            before: [(libc::sighandler_t, bool); 2],
            submitted: mpsc::Sender<()>,
            count: usize,
        }
        impl Turns for Between {
            fn multimodal(&self) -> bool {
                false
            }
            fn submit(&mut self, _: String) -> anyhow::Result<()> {
                assert_eq!(actions(), self.before);
                self.count += 1;
                Ok(self.submitted.send(())?)
            }
            fn clear(&mut self) {}
            fn settings(&mut self) -> Option<&mut super::super::Settings> {
                None
            }
        }

        let (mut master, mut slave) = (-1, -1);
        let null = std::ptr::null_mut();
        // SAFETY: the pointers are valid or null, and nothing else owns `master`.
        let mut keys = unsafe {
            let opened = libc::openpty(&mut master, &mut slave, null, null.cast(), null.cast());
            assert_eq!(opened, 0);
            for fd in [libc::STDIN_FILENO, libc::STDOUT_FILENO] {
                assert_eq!(libc::dup2(slave, fd), fd);
            }
            std::fs::File::from_raw_fd(master)
        };
        let mut screen = keys.try_clone().unwrap();
        std::thread::spawn(move || std::io::copy(&mut screen, &mut std::io::sink()));

        let rt = tokio::runtime::Runtime::new().unwrap();
        let _guard = rt.enter();
        let _interrupt =
            crate::signals::listen(tokio::signal::unix::SignalKind::interrupt()).unwrap();
        let before = actions();
        assert!(before[0].1);

        let (submitted, next) = mpsc::channel();
        std::thread::spawn(move || {
            for line in ["one\r", "two\r", "/bye\r"] {
                let start = std::time::Instant::now();
                let ready = |now: [(libc::sighandler_t, bool); 2]| {
                    (0..2).all(|i| now[i].0 != before[i].0 && now[i].1)
                };
                while !ready(actions()) {
                    if start.elapsed().as_secs() > 60 {
                        eprintln!("before {before:x?}, at the prompt {:x?}", actions());
                        std::process::exit(1);
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                keys.write_all(line.as_bytes()).unwrap();
                next.recv().ok();
            }
            // Keeps the terminal until the process ends.
            std::mem::forget(keys);
        });
        let mut between = Between {
            before,
            submitted,
            count: 0,
        };
        run("m", &mut between).unwrap();
        assert_eq!(between.count, 2);
        assert_eq!(actions(), before);
        eprintln!("prompted twice");
    }
}
