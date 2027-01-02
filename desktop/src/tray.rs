//! macOS and Windows: a tray-icon on a tao event loop.

use std::sync::Arc;
use std::time::Instant;

use tao::event::{Event, StartCause};
use tao::event_loop::{ControlFlow, EventLoopBuilder};
use tray_icon::menu::{Menu, MenuEvent, MenuItem};
use tray_icon::{Icon, MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};

use crate::daemon::{Daemon, IDLE, STARTING};
use crate::icon::Painter;
use crate::motion::{Motion, Pose};

enum UserEvent {
    Tray(TrayIconEvent),
    Menu(MenuEvent),
    Tooltip(&'static str),
}

pub fn run() -> ! {
    #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
    let mut event_loop = EventLoopBuilder::<UserEvent>::with_user_event().build();
    #[cfg(target_os = "macos")]
    {
        use tao::platform::macos::{ActivationPolicy, EventLoopExtMacOS};
        event_loop.set_activation_policy(ActivationPolicy::Accessory);
    }

    let proxy = event_loop.create_proxy();
    TrayIconEvent::set_event_handler(Some({
        let proxy = proxy.clone();
        move |event| {
            let _ = proxy.send_event(UserEvent::Tray(event));
        }
    }));
    MenuEvent::set_event_handler(Some(Arc::new({
        let proxy = proxy.clone();
        move |event| {
            let _ = proxy.send_event(UserEvent::Menu(event));
        }
    })));
    let daemon = Daemon::new(move |tooltip| {
        let _ = proxy.send_event(UserEvent::Tooltip(tooltip));
    });

    let open = MenuItem::new("Open", true, None);
    let quit = MenuItem::new("Quit", true, None);
    let menu = Menu::with_items(&[&open, &quit]).expect("tray menu");
    let mut tray = None;
    // 22 points on a Retina macOS menu bar, 16 to 32 pixels on Windows.
    let mut painter = Painter::new(if cfg!(target_os = "macos") { 64 } else { 32 });
    let mut picture = move |pose: &Pose| {
        let side = painter.side();
        Icon::from_rgba(painter.draw(pose), side, side).expect("tray icon")
    };
    let mut motion = Motion::new(Instant::now());

    event_loop.run(move |event, _, flow| {
        match event {
            // macOS needs the icon made once the loop runs.
            Event::NewEvents(StartCause::Init) => {
                tray = Some(
                    TrayIconBuilder::new()
                        .with_icon(picture(&Pose::default()))
                        .with_tooltip(IDLE)
                        .with_menu(Box::new(menu.clone()))
                        .with_menu_on_left_click(false)
                        .build()
                        .expect("tray icon"),
                );
                daemon.start(false);
            }
            Event::UserEvent(UserEvent::Tray(TrayIconEvent::Click {
                button: MouseButton::Left | MouseButton::Middle,
                button_state: MouseButtonState::Up,
                ..
            })) => daemon.start(true),
            Event::UserEvent(UserEvent::Menu(event)) if event.id == *open.id() => {
                daemon.start(true);
            }
            Event::UserEvent(UserEvent::Menu(event)) if event.id == *quit.id() => {
                daemon.stop();
                // Without this the icon lingers in the tray until hovered.
                tray = None;
                *flow = ControlFlow::Exit;
                return;
            }
            Event::UserEvent(UserEvent::Tooltip(tooltip)) => {
                motion.set_starting(tooltip == STARTING, Instant::now());
                if let Some(tray) = &tray {
                    let _ = tray.set_tooltip(Some(tooltip));
                }
            }
            _ => {}
        }
        // Mouse moves wake the loop too; `step` draws only when it is time.
        if let Some(tray) = &tray
            && let Some(pose) = motion.step(Instant::now())
        {
            let _ = tray.set_icon(Some(picture(&pose)));
        }
        *flow = ControlFlow::WaitUntil(motion.next());
    })
}
