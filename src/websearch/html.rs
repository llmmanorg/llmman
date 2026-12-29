//! The readable text of an HTML page, as light Markdown: headings, list
//! items, links and preformatted text; scripts, styles and tags are dropped.
//! Reads each byte a bounded number of times, whatever the page holds.

use reqwest::Url;

use super::Page;

/// Most links reported.
const MAX_LINKS: usize = 500;

/// Most bytes of links reported: a short link can stand for a long address.
const MAX_LINK_BYTES: usize = 256 << 10;

/// Bytes of text after which links lose their address: more than is returned,
/// and a short link can stand for a long address.
const MAX_LINKED: usize = 4 * super::fetch::MAX_PAGE_CHARS;

/// Elements whose content is not text to read.
const SKIPPED: [&str; 7] = [
    "script", "style", "noscript", "template", "svg", "iframe", "textarea",
];

/// Elements that start and end a line.
const BLOCKS: [&str; 34] = [
    "address",
    "article",
    "aside",
    "blockquote",
    "br",
    "dd",
    "details",
    "div",
    "dl",
    "dt",
    "fieldset",
    "figcaption",
    "figure",
    "footer",
    "form",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "hr",
    "li",
    "main",
    "nav",
    "ol",
    "p",
    "pre",
    "section",
    "summary",
    "table",
    "tr",
    "ul",
];

pub(super) fn read(html: &str, base: &Url) -> Page {
    let mut out = Text::default();
    let mut title = String::new();
    let mut links: Vec<String> = Vec::new();
    let mut link_bytes = 0;
    // Where the open link's text starts in `out`, and its address.
    let mut link: Option<(usize, String)> = None;
    let mut rest = html;
    while let Some(at) = rest.find('<') {
        out.push(&rest[..at]);
        rest = &rest[at..];
        if let Some(comment) = rest.strip_prefix("<!--") {
            rest = comment.split_once("-->").map_or("", |(_, after)| after);
            continue;
        }
        let Some(tag) = Tag::parse(rest) else {
            // A bare `<` is text.
            out.push("<");
            rest = &rest[1..];
            continue;
        };
        rest = &rest[tag.len..];
        let name = tag.name.as_str();
        if !tag.closing && (name == "title" || SKIPPED.contains(&name)) {
            let end = find_close(rest, name);
            if name == "title" && title.is_empty() {
                title = one_line(&unescape(&rest[..end]));
            }
            rest = &rest[end..];
            continue;
        }
        if name == "a" {
            if let Some((start, href)) = link.take() {
                out.end_link(start, &href);
            }
            let href = tag.href.filter(|_| !tag.closing);
            if let Some(url) = href.and_then(|h| base.join(unescape(&h).trim()).ok()) {
                if matches!(url.scheme(), "http" | "https") {
                    let url = url.to_string();
                    let room = links.len() < MAX_LINKS && link_bytes + url.len() <= MAX_LINK_BYTES;
                    if room && !links.contains(&url) {
                        link_bytes += url.len();
                        links.push(url.clone());
                    }
                    link = Some((out.start_link(), url));
                }
            }
        } else if BLOCKS.contains(&name) {
            let heading = name.strip_prefix('h').and_then(|n| n.parse::<usize>().ok());
            out.line_break(if heading.is_some() || name == "p" {
                2
            } else {
                1
            });
            match (tag.closing, heading) {
                (false, Some(level)) => out.mark(&format!("{} ", "#".repeat(level))),
                (false, None) if name == "li" => out.mark("- "),
                _ => {}
            }
            if name == "pre" {
                out.verbatim = !tag.closing;
            }
        } else if name == "td" || name == "th" {
            out.push(" ");
        }
    }
    out.push(rest);
    if let Some((start, href)) = link {
        out.end_link(start, &href);
    }
    Page {
        title,
        content: out.text.trim().to_string(),
        links,
    }
}

/// The text so far, runs of space collapsed as a browser does.
#[derive(Default)]
struct Text {
    text: String,
    /// Line breaks owed before the next text.
    breaks: usize,
    space: bool,
    verbatim: bool,
}

impl Text {
    fn push(&mut self, raw: &str) {
        let text = unescape(raw);
        if self.verbatim {
            if !text.is_empty() {
                self.settle();
                self.text.push_str(&text);
            }
            return;
        }
        for c in text.chars() {
            if c.is_whitespace() {
                self.space = true;
            } else {
                self.settle();
                self.text.push(c);
            }
        }
    }

    /// Writes the breaks or the space owed.
    fn settle(&mut self) {
        let fresh = self.text.is_empty() || self.text.ends_with('\n');
        if self.breaks > 0 && !self.text.is_empty() {
            self.text.push_str(&"\n".repeat(self.breaks));
        } else if self.space && !fresh {
            self.text.push(' ');
        }
        self.breaks = 0;
        self.space = false;
    }

    fn line_break(&mut self, lines: usize) {
        self.breaks = self.breaks.max(lines);
    }

    /// A Markdown marker at the start of a line.
    fn mark(&mut self, marker: &str) {
        self.settle();
        self.text.push_str(marker);
    }

    fn start_link(&mut self) -> usize {
        self.settle();
        self.text.push('[');
        self.text.len()
    }

    fn end_link(&mut self, start: usize, href: &str) {
        // An image or an icon: a link with nothing to read.
        if self.text.len() == start {
            self.text.pop();
        } else if self.text.len() < MAX_LINKED {
            self.text.push_str(&format!("]({href})"));
        } else {
            self.text.push(']');
        }
    }
}

struct Tag {
    name: String,
    closing: bool,
    href: Option<String>,
    /// Bytes from `<` through `>`.
    len: usize,
}

impl Tag {
    /// The tag `html` starts with; `None` when its `<` starts none. A tag the
    /// page ends in the middle of takes the rest of the page.
    fn parse(html: &str) -> Option<Tag> {
        let body = &html[1..];
        let closing = body.starts_with('/');
        let named = &body[usize::from(closing)..];
        if !named.starts_with(|c: char| c.is_ascii_alphabetic() || c == '!' || c == '?') {
            return None;
        }
        let name_len = named
            .find(|c: char| c.is_whitespace() || c == '>' || c == '/')
            .unwrap_or(named.len());
        let name = named[..name_len].to_ascii_lowercase();
        let mut rest = &named[name_len..];
        let mut href = None;
        loop {
            rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == '/');
            if rest.is_empty() || rest.starts_with('>') {
                break;
            }
            let end = rest
                .char_indices()
                .find(|(i, c)| c.is_whitespace() || *c == '>' || (*c == '=' && *i > 0))
                .map_or(rest.len(), |(i, _)| i);
            let attribute = &rest[..end];
            rest = rest[end..].trim_start();
            let Some(value) = rest.strip_prefix('=') else {
                continue;
            };
            let value = value.trim_start();
            let (value, after) = match value.chars().next() {
                Some(quote @ ('"' | '\'')) => {
                    value[1..].split_once(quote).unwrap_or((&value[1..], ""))
                }
                _ => value.split_at(
                    value
                        .find(|c: char| c.is_whitespace() || c == '>')
                        .unwrap_or(value.len()),
                ),
            };
            if attribute.eq_ignore_ascii_case("href") && href.is_none() {
                href = Some(value.to_string());
            }
            rest = after;
        }
        let rest = rest.strip_prefix('>').unwrap_or(rest);
        Some(Tag {
            name,
            closing,
            href,
            len: html.len() - rest.len(),
        })
    }
}

/// Where `</name` is in `html`, or its end.
fn find_close(html: &str, name: &str) -> usize {
    let bytes = html.as_bytes();
    let mut from = 0;
    while let Some(at) = html[from..].find("</").map(|i| from + i) {
        let named = &bytes[at + 2..];
        let ends = |b: &u8| b.is_ascii_whitespace() || matches!(b, b'>' | b'/');
        if named.len() >= name.len()
            && named[..name.len()].eq_ignore_ascii_case(name.as_bytes())
            && named.get(name.len()).is_none_or(ends)
        {
            return at;
        }
        from = at + 2;
    }
    html.len()
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `text` with the character references people write replaced; an unknown one
/// stays as it is.
fn unescape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let end = rest.bytes().take(12).position(|b| b == b';');
        match end.and_then(|end| Some((character(&rest[1..end])?, end))) {
            Some((c, end)) => {
                out.push(c);
                rest = &rest[end + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

fn character(name: &str) -> Option<char> {
    if let Some(number) = name.strip_prefix('#') {
        let code = match number.strip_prefix(['x', 'X']) {
            Some(hex) => u32::from_str_radix(hex, 16),
            None => number.parse(),
        };
        return char::from_u32(code.ok()?).filter(|c| *c != '\0');
    }
    Some(match name {
        "amp" => '&',
        "lt" => '<',
        "gt" => '>',
        "quot" => '"',
        "apos" => '\'',
        "nbsp" => ' ',
        "ndash" => '–',
        "mdash" => '—',
        "hellip" => '…',
        "lsquo" => '‘',
        "rsquo" => '’',
        "ldquo" => '“',
        "rdquo" => '”',
        "laquo" => '«',
        "raquo" => '»',
        "bull" => '•',
        "middot" => '·',
        "copy" => '©',
        "reg" => '®',
        "trade" => '™',
        "deg" => '°',
        "times" => '×',
        "euro" => '€',
        "pound" => '£',
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(html: &str) -> Page {
        read(html, &Url::parse("https://example.com/dir/page").unwrap())
    }

    #[test]
    fn a_page_reads_as_light_markdown() {
        let page = page(
            "<!DOCTYPE html><html><head><title>A &amp; B\n page</title>\
             <style>p { color: red }</style><script>if (a < b) { '</p></scripts>' }</script></head>\
             <body><!-- <p>hidden</p> --><h1>Top</h1><p>One   <b>bold</b>\nline.</p>\
             <ul><li>first<li><a href='../x?a=1&amp;b=2'>second</a></ul>\
             <a href=\"/icon\"><img src=i></a><a href=\"mailto:a@b\">mail</a>\
             <pre>a\n  b</pre>1 < 2</body></html>",
        );
        assert_eq!(page.title, "A & B page");
        assert_eq!(
            page.content,
            "# Top\n\nOne bold line.\n\n- first\n- [second](https://example.com/x?a=1&b=2)\n\
             mail\na\n  b\n1 < 2"
        );
        assert_eq!(
            page.links,
            ["https://example.com/x?a=1&b=2", "https://example.com/icon"]
        );
    }

    #[test]
    fn character_references_are_read() {
        assert_eq!(unescape("&#39;&#x20AC;&nbsp;&bogus; & &"), "'€ &bogus; & &");
        assert_eq!(unescape("&#0;&#xD800;&é;"), "&#0;&#xD800;&é;");
    }

    /// Each of these once took a scan to the end of the page per tag, or
    /// could cut a character in half.
    #[test]
    fn a_malformed_page_ends_and_does_not_panic() {
        for piece in [
            "<a \"",
            "<a href='",
            "<!--",
            "<script>",
            "<",
            "</",
            "<é",
            "&",
            "<p",
            "<a href=x>",
        ] {
            page(&piece.repeat(20_000));
        }
        let base = format!("https://example.com/{}/", "p".repeat(4000));
        let mut page_of_links = "<a href=x>x</a>".repeat(20_000);
        for i in 0..MAX_LINKS {
            page_of_links.push_str(&format!("<a href={i}>x</a>"));
        }
        let read = read(&page_of_links, &Url::parse(&base).unwrap());
        assert!(read.content.len() < 2 * MAX_LINKED);
        let listed: usize = read.links.iter().map(String::len).sum();
        assert!(!read.links.is_empty() && listed <= MAX_LINK_BYTES);
        assert_eq!(page("a<b").content, "a");
        assert_eq!(page("a <é> b").content, "a <é> b");
    }
}
