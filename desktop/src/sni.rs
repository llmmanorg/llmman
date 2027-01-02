//! Linux: a StatusNotifierItem over D-Bus, with no GTK.

use std::sync::Arc;
use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::time::Instant;

use ksni::blocking::TrayMethods;
use ksni::menu::{MenuItem, StandardItem};

use crate::daemon::{Daemon, IDLE, STARTING};
use crate::icon::Painter;
use crate::motion::{Motion, Pose};

enum Event {
    Tooltip(&'static str),
    Quit,
}

struct Tray {
    daemon: Arc<Daemon>,
    events: Sender<Event>,
    tooltip: &'static str,
    icons: Vec<ksni::Icon>,
}

impl ksni::Tray for Tray {
    fn id(&self) -> String {
        "llmman-desktop".into()
    }

    fn title(&self) -> String {
        "llmman".into()
    }

    fn icon_pixmap(&self) -> Vec<ksni::Icon> {
        self.icons.clone()
    }

    fn tool_tip(&self) -> ksni::ToolTip {
        ksni::ToolTip {
            title: self.tooltip.into(),
            ..Default::default()
        }
    }

    fn activate(&mut self, _x: i32, _y: i32) {
        self.daemon.start(true);
    }

    /// A middle click, on most hosts.
    fn secondary_activate(&mut self, x: i32, y: i32) {
        self.activate(x, y);
    }

    fn menu(&self) -> Vec<MenuItem<Self>> {
        vec![
            StandardItem {
                label: "Open".into(),
                activate: Box::new(|tray: &mut Tray| tray.daemon.start(true)),
                ..Default::default()
            }
            .into(),
            StandardItem {
                label: "Quit".into(),
                activate: Box::new(|tray: &mut Tray| {
                    let _ = tray.events.send(Event::Quit);
                }),
                ..Default::default()
            }
            .into(),
        ]
    }
}

fn draw(painters: &mut [Painter], pose: &Pose) -> Vec<ksni::Icon> {
    painters
        .iter_mut()
        .map(|painter| ksni::Icon {
            width: painter.side() as i32,
            height: painter.side() as i32,
            data: argb(&painter.draw(pose)),
        })
        .collect()
}

/// StatusNotifierItem pixmaps are ARGB32 in network byte order.
fn argb(rgba: &[u8]) -> Vec<u8> {
    let (pixels, _) = rgba.as_chunks::<4>();
    pixels
        .iter()
        .flat_map(|&[r, g, b, a]| [a, r, g, b])
        .collect()
}

/// Runs until Quit. Without a StatusNotifierWatcher (no tray host yet, say
/// at login) the icon appears once one does.
pub fn run() {
    let (events, inbox) = channel();
    let daemon = Daemon::new({
        let events = events.clone();
        move |tooltip| {
            let _ = events.send(Event::Tooltip(tooltip));
        }
    });
    // The sizes offered to the tray host.
    let mut painters = [32, 64].map(Painter::new);
    let tray = Tray {
        daemon: daemon.clone(),
        events,
        tooltip: IDLE,
        icons: draw(&mut painters, &Pose::default()),
    };
    let handle = match tray.assume_sni_available(true).spawn() {
        Ok(handle) => handle,
        Err(e) => return eprintln!("llmman-desktop: no tray: {e}"),
    };
    daemon.start(false);
    let mut motion = Motion::new(Instant::now());
    loop {
        let wait = motion.next().saturating_duration_since(Instant::now());
        match inbox.recv_timeout(wait) {
            Ok(Event::Tooltip(tooltip)) => {
                motion.set_starting(tooltip == STARTING, Instant::now());
                handle.update(|tray| tray.tooltip = tooltip);
            }
            Err(RecvTimeoutError::Timeout) => {
                if let Some(pose) = motion.step(Instant::now()) {
                    let icons = draw(&mut painters, &pose);
                    // The menu stays the same, so an open one stays open.
                    handle.update(|tray| tray.icons = icons);
                }
            }
            Ok(Event::Quit) | Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    daemon.stop();
    handle.shutdown().wait();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argb_moves_alpha_first() {
        assert_eq!(argb(&[1, 2, 3, 4, 5, 6, 7, 8]), [4, 1, 2, 3, 8, 5, 6, 7]);
    }

    #[test]
    fn menu_is_open_and_quit() {
        let tray = Tray {
            daemon: Daemon::new(|_| {}),
            events: channel().0,
            tooltip: IDLE,
            icons: Vec::new(),
        };
        let labels: Vec<_> = ksni::Tray::menu(&tray)
            .into_iter()
            .map(|item| match item {
                MenuItem::Standard(item) => item.label,
                _ => panic!("not a standard item"),
            })
            .collect();
        assert_eq!(labels, ["Open", "Quit"]);
    }
}
