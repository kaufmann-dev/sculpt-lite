//! Flat widgets and vector icons in `trislice`'s style.

use eframe::egui::{
    self, Align, Align2, Color32, FontId, Frame, Layout, Margin, Painter, Pos2, Rect, Response,
    RichText, Role, Sense, Shape, Stroke, StrokeKind, TextureHandle, Ui, Vec2, WidgetInfo, pos2,
    vec2,
};

use crate::{look::Look, theme};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    FolderOpen,
    Export,
    Undo,
    Redo,
    Frame,
    Wireframe,
    Orthographic,
    Help,
    Edit,
    Check,
    Close,
    AlertCircle,
}

/// Paints a crisp vector icon inside `rect`.
pub fn paint_icon(painter: &Painter, rect: Rect, icon: Icon, color: Color32) {
    let s = rect.width().min(rect.height());
    let o = rect.center() - vec2(s * 0.5, s * 0.5);
    let p = |x: f32, y: f32| pos2(o.x + x * s, o.y + y * s);
    let stroke = Stroke::new((s * 0.095).clamp(1.25, 2.0), color);

    match icon {
        Icon::FolderOpen => {
            painter.add(Shape::closed_line(
                vec![
                    p(0.12, 0.24),
                    p(0.40, 0.24),
                    p(0.50, 0.34),
                    p(0.88, 0.34),
                    p(0.88, 0.80),
                    p(0.12, 0.80),
                ],
                stroke,
            ));
        }
        Icon::Export => {
            painter.line_segment([p(0.50, 0.62), p(0.50, 0.14)], stroke);
            painter.add(Shape::line(
                vec![p(0.30, 0.32), p(0.50, 0.12), p(0.70, 0.32)],
                stroke,
            ));
            painter.add(Shape::line(
                vec![p(0.14, 0.62), p(0.14, 0.86), p(0.86, 0.86), p(0.86, 0.62)],
                stroke,
            ));
        }
        Icon::Undo | Icon::Redo => {
            let flip = |point: Pos2| {
                if icon == Icon::Redo {
                    pos2(2.0 * rect.center().x - point.x, point.y)
                } else {
                    point
                }
            };
            let mut path = vec![p(0.20, 0.42), p(0.58, 0.42)];
            path.extend((0..=10).map(|i| {
                let angle = -std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * (i as f32 / 10.0);
                p(0.58, 0.60) + vec2(angle.cos(), angle.sin()) * s * 0.18
            }));
            path.push(p(0.36, 0.78));
            painter.add(Shape::line(path.into_iter().map(flip).collect(), stroke));
            painter.add(Shape::line(
                vec![
                    flip(p(0.36, 0.26)),
                    flip(p(0.20, 0.42)),
                    flip(p(0.36, 0.58)),
                ],
                stroke,
            ));
        }
        Icon::Frame => {
            for (x, dx) in [(0.14, 0.20), (0.86, -0.20)] {
                for (y, dy) in [(0.14, 0.20), (0.86, -0.20)] {
                    painter.add(Shape::line(
                        vec![p(x + dx, y), p(x, y), p(x, y + dy)],
                        stroke,
                    ));
                }
            }
            painter.circle_filled(rect.center(), s * 0.10, color);
        }
        Icon::Wireframe => {
            let (top, left, right) = (p(0.50, 0.12), p(0.10, 0.84), p(0.90, 0.84));
            painter.add(Shape::closed_line(vec![top, left, right], stroke));
            painter.add(Shape::closed_line(
                vec![p(0.30, 0.48), p(0.70, 0.48), p(0.50, 0.84)],
                Stroke::new((s * 0.07).clamp(1.0, 1.5), color),
            ));
        }
        Icon::Orthographic => {
            // A cube with parallel edges.
            let corner = p(0.50, 0.50);
            painter.add(Shape::closed_line(
                vec![
                    p(0.50, 0.08),
                    p(0.86, 0.29),
                    p(0.86, 0.71),
                    p(0.50, 0.92),
                    p(0.14, 0.71),
                    p(0.14, 0.29),
                ],
                stroke,
            ));
            for end in [p(0.14, 0.29), p(0.86, 0.29), p(0.50, 0.92)] {
                painter.line_segment([corner, end], stroke);
            }
        }
        Icon::Help => {
            painter.circle_stroke(rect.center(), s * 0.39, stroke);
            painter.text(
                rect.center() + vec2(0.0, 0.5),
                Align2::CENTER_CENTER,
                "?",
                FontId::proportional((s * 0.62).max(10.0)),
                color,
            );
        }
        Icon::Edit => {
            painter.add(Shape::closed_line(
                vec![
                    p(0.14, 0.86),
                    p(0.20, 0.62),
                    p(0.68, 0.14),
                    p(0.86, 0.32),
                    p(0.38, 0.80),
                ],
                stroke,
            ));
            painter.line_segment([p(0.56, 0.26), p(0.74, 0.44)], stroke);
        }
        Icon::Check => {
            painter.add(Shape::line(
                vec![p(0.16, 0.54), p(0.40, 0.76), p(0.84, 0.26)],
                stroke,
            ));
        }
        Icon::Close => {
            painter.line_segment([p(0.24, 0.24), p(0.76, 0.76)], stroke);
            painter.line_segment([p(0.76, 0.24), p(0.24, 0.76)], stroke);
        }
        Icon::AlertCircle => {
            painter.circle_stroke(rect.center(), s * 0.39, stroke);
            painter.line_segment([p(0.50, 0.28), p(0.50, 0.56)], stroke);
            painter.circle_filled(p(0.50, 0.70), (s * 0.065).max(1.0), color);
        }
    }
}

/// Loads the logo without its tile as a texture that stays smooth at toolbar size.
pub fn load_logo(ctx: &egui::Context) -> TextureHandle {
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/emblem.png"))
        .expect("the bundled emblem is a valid PNG");
    ctx.load_texture(
        "logo",
        egui::ColorImage::from_rgba_unmultiplied(
            [icon.width as usize, icon.height as usize],
            &icon.rgba,
        ),
        egui::TextureOptions::LINEAR.with_mipmap_mode(Some(egui::TextureFilter::Linear)),
    )
}

/// The logo in a `slot`, `size` points wide.
pub fn brand_mark(ui: &mut Ui, logo: &TextureHandle, slot: Vec2, size: f32) {
    let (rect, _) = ui.allocate_exact_size(slot, Sense::hover());
    ui.painter().image(
        logo.id(),
        Rect::from_center_size(rect.center(), Vec2::splat(size)),
        Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
        Color32::WHITE,
    );
}

/// How a button looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Secondary,
    Primary,
    Danger,
}

fn kind_colors(kind: Kind, hovered: bool) -> (Color32, Color32, Color32) {
    match (kind, hovered) {
        (Kind::Secondary, false) => (theme::CONTROL, theme::BORDER_SUBTLE, theme::TEXT),
        (Kind::Secondary, true) => (theme::HOVERED, theme::BORDER, theme::TEXT),
        (Kind::Primary, false) => (theme::SELECTED, theme::BORDER_STRONG, theme::TEXT),
        (Kind::Primary, true) => (theme::SELECTED, theme::TEXT_SECONDARY, theme::TEXT),
        (Kind::Danger, false) => (theme::ERROR_BG, theme::ERROR_BORDER, theme::ERROR),
        (Kind::Danger, true) => (theme::ERROR_BORDER, theme::ERROR, theme::TEXT),
    }
}

fn focus_ring(ui: &Ui, response: &Response, radius: f32) {
    if response.has_focus() {
        ui.painter().rect_stroke(
            response.rect,
            radius,
            Stroke::new(2.0, theme::FOCUS),
            StrokeKind::Inside,
        );
    }
}

/// Square flat icon button (28 × 28) with hover, disabled and focus states.
pub fn icon_button(ui: &mut Ui, icon: Icon, label: &str, enabled: bool, tooltip: &str) -> Response {
    ui.add_enabled_ui(enabled, |ui| {
        let (rect, response) = ui.allocate_exact_size(Vec2::splat(28.0), Sense::click());
        response.widget_info(|| WidgetInfo::labeled(Role::Button, ui.is_enabled(), label));
        let (fill, border, fg) = if response.hovered() {
            (theme::HOVERED, theme::BORDER, theme::TEXT)
        } else {
            (Color32::TRANSPARENT, Color32::TRANSPARENT, theme::MUTED)
        };
        ui.painter().rect(
            rect,
            theme::RADIUS,
            fill,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        focus_ring(ui, &response, theme::RADIUS);
        paint_icon(
            ui.painter(),
            Rect::from_center_size(rect.center(), Vec2::splat(15.0)),
            icon,
            fg,
        );
        response.on_hover_text(tooltip)
    })
    .inner
}

/// A round sample of a look, 24 points wide.
pub fn look_swatch(ui: &mut Ui, look: Look, selected: bool, tooltip: &str) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(24.0), Sense::click());
    response.widget_info(|| WidgetInfo {
        selected: Some(selected),
        ..WidgetInfo::labeled(Role::RadioButton, ui.is_enabled(), look.label())
    });
    let style = look.style();
    let painter = ui.painter();
    let border = if selected {
        Stroke::new(2.0, theme::FOCUS)
    } else if response.hovered() {
        Stroke::new(1.0, theme::TEXT_SECONDARY)
    } else {
        Stroke::new(1.0, theme::BORDER)
    };
    painter.rect(
        rect,
        theme::RADIUS,
        style.background,
        border,
        StrokeKind::Inside,
    );
    let center = rect.center();
    if style.color_by_direction {
        for (offset, color) in [
            (vec2(0.0, -2.6), Color32::from_rgb(130, 214, 130)),
            (vec2(-2.4, 1.6), Color32::from_rgb(214, 122, 160)),
            (vec2(2.4, 1.6), Color32::from_rgb(128, 134, 232)),
        ] {
            painter.circle_filled(center + offset, 4.0, color);
        }
    } else {
        // The side away from the light is darker, most of all with light from the side.
        let shade = style.ambient[0] + style.fill.strength;
        let [right, up, _] = style.key.direction;
        painter.circle_filled(center, 6.5, style.surface.gamma_multiply(shade).to_opaque());
        painter.circle_filled(center + vec2(right, -up) * 2.4, 4.6, style.surface);
    }
    focus_ring(ui, &response, theme::RADIUS);
    response.on_hover_text(tooltip)
}

/// A text button with an optional leading icon.
#[derive(Clone, Copy, Debug)]
pub struct Button<'a> {
    label: &'a str,
    kind: Kind,
    icon: Option<Icon>,
    shortcut: Option<&'a str>,
    enabled: bool,
    selected: Option<bool>,
}

impl<'a> Button<'a> {
    pub fn new(label: &'a str, kind: Kind) -> Self {
        Self {
            label,
            kind,
            icon: None,
            shortcut: None,
            enabled: true,
            selected: None,
        }
    }

    pub fn icon(mut self, icon: Icon) -> Self {
        self.icon = Some(icon);
        self
    }

    /// Shows a keyboard shortcut as a keycap at the end.
    pub fn shortcut(mut self, shortcut: &'a str) -> Self {
        self.shortcut = Some(shortcut);
        self
    }

    pub fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Makes the button a toggle that is on or off.
    pub fn selected(mut self, selected: bool) -> Self {
        self.selected = Some(selected);
        if selected {
            self.kind = Kind::Primary;
        }
        self
    }

    fn width(&self, ui: &Ui) -> f32 {
        let label = ui
            .painter()
            .layout_no_wrap(self.label.into(), FontId::proportional(12.5), theme::TEXT)
            .size()
            .x;
        let icon = if self.icon.is_some() { 18.0 } else { 0.0 };
        (label + icon + self.keycap_width(ui) + 18.0).ceil()
    }

    /// The width of the keycap and the gap before it.
    fn keycap_width(&self, ui: &Ui) -> f32 {
        self.shortcut.map_or(0.0, |text| {
            ui.painter()
                .layout_no_wrap(text.into(), FontId::monospace(10.5), theme::MUTED)
                .size()
                .x
                + 18.0
        })
    }

    pub fn show(self, ui: &mut Ui) -> Response {
        let width = self.width(ui);
        self.show_sized(ui, width)
    }

    /// Shows the button `width` points wide with its content centred; long labels are cut.
    pub fn show_sized(self, ui: &mut Ui, width: f32) -> Response {
        ui.add_enabled_ui(self.enabled, |ui| {
            let (rect, response) = ui.allocate_exact_size(vec2(width, 28.0), Sense::click());
            response.widget_info(|| WidgetInfo {
                selected: self.selected,
                ..WidgetInfo::labeled(Role::Button, ui.is_enabled(), self.label)
            });
            let (fill, border, fg) = kind_colors(self.kind, response.hovered());
            let painter = ui.painter();
            painter.rect(
                rect,
                theme::RADIUS,
                fill,
                Stroke::new(1.0, border),
                StrokeKind::Inside,
            );
            focus_ring(ui, &response, theme::RADIUS);
            let icon_w = if self.icon.is_some() { 18.0 } else { 0.0 };
            let key_w = self.keycap_width(ui);
            let mut job = egui::text::LayoutJob::simple_singleline(
                self.label.into(),
                FontId::proportional(12.5),
                fg,
            );
            job.wrap = egui::text::TextWrapping::truncate_at_width(
                (width - icon_w - key_w - 12.0).max(8.0),
            );
            let galley = painter.layout_job(job);
            let mut x = rect.center().x - (icon_w + galley.size().x + key_w) * 0.5;
            if let Some(icon) = self.icon {
                paint_icon(
                    painter,
                    Rect::from_center_size(pos2(x + 7.0, rect.center().y), Vec2::splat(14.0)),
                    icon,
                    fg,
                );
                x += icon_w;
            }
            painter.galley(pos2(x, rect.center().y - galley.size().y * 0.5), galley, fg);
            if let Some(text) = self.shortcut {
                let key =
                    painter.layout_no_wrap(text.into(), FontId::monospace(10.5), theme::MUTED);
                let key_width = key.size().x + 10.0;
                let key_rect = Rect::from_center_size(
                    pos2(rect.right() - 7.0 - key_width * 0.5, rect.center().y),
                    vec2(key_width, 18.0),
                );
                painter.rect(
                    key_rect,
                    theme::RADIUS_SM,
                    theme::WELL,
                    Stroke::new(1.0, theme::BORDER),
                    StrokeKind::Inside,
                );
                painter.galley(key_rect.center() - key.size() * 0.5, key, theme::MUTED);
            }
            response
        })
        .inner
    }
}

/// Recessed selector for mutually exclusive options `(value, label)`, sharing the
/// available width equally. Returns the newly chosen option.
pub fn segmented_toggle<T: PartialEq + Copy>(
    ui: &mut Ui,
    value: T,
    choices: &[(T, &str)],
    tooltip: &str,
) -> Option<T> {
    let mut chosen = None;
    Frame::new()
        .fill(theme::WELL)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(theme::RADIUS)
        .inner_margin(1.0)
        .show(ui, |ui| {
            let gap = 2.0;
            let count = choices.len().max(1) as f32;
            let width = ((ui.available_width() - gap * (count - 1.0)) / count).max(24.0);
            // Rows are at least as tall as a control, which would pad the segments.
            ui.spacing_mut().interact_size.y = 24.0;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for &(choice, label) in choices {
                    let selected = value == choice;
                    {
                        let (rect, response) =
                            ui.allocate_exact_size(vec2(width, 24.0), Sense::click());
                        response.widget_info(|| {
                            WidgetInfo::selected(Role::Button, ui.is_enabled(), selected, label)
                        });
                        let (fill, border, fg) = if selected {
                            (theme::SELECTED, theme::BORDER_STRONG, theme::TEXT)
                        } else if response.hovered() {
                            (theme::HOVERED, Color32::TRANSPARENT, theme::TEXT)
                        } else {
                            (
                                Color32::TRANSPARENT,
                                Color32::TRANSPARENT,
                                theme::TEXT_SECONDARY,
                            )
                        };
                        ui.painter().rect(
                            rect,
                            theme::RADIUS_SM,
                            fill,
                            Stroke::new(1.0, border),
                            StrokeKind::Inside,
                        );
                        focus_ring(ui, &response, theme::RADIUS_SM);
                        ui.painter().text(
                            rect.center(),
                            Align2::CENTER_CENTER,
                            label,
                            FontId::proportional(11.5),
                            fg,
                        );
                        if response.on_hover_text(tooltip).clicked() && !selected {
                            chosen = Some(choice);
                        }
                    }
                }
            });
        });
    chosen
}

/// A one-pixel separator line across the available width.
pub fn hairline(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 1.0), Sense::hover());
    ui.painter().hline(
        rect.x_range(),
        rect.center().y,
        Stroke::new(1.0, theme::BORDER_SUBTLE),
    );
}

/// A short vertical separator between groups of toolbar buttons.
pub fn separator(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(8.0, 20.0), Sense::hover());
    ui.painter().vline(
        rect.center().x,
        rect.y_range(),
        Stroke::new(1.0, theme::BORDER),
    );
}

/// Quiet uppercase caption above a card.
pub fn section_label(ui: &mut Ui, title: &str) {
    ui.label(
        RichText::new(title.to_uppercase())
            .size(10.5)
            .color(theme::MUTED),
    );
}

/// Quiet label above or beside a single control.
pub fn field_label(ui: &mut Ui, text: &str) -> Response {
    ui.label(RichText::new(text).size(11.5).color(theme::TEXT_SECONDARY))
}

/// Collapsible section: an uppercase caption with a flat raised card below it.
pub fn section(
    ui: &mut Ui,
    id: &str,
    title: &str,
    default_open: bool,
    add_contents: impl FnOnce(&mut Ui),
) {
    let caption = RichText::new(title.to_uppercase())
        .size(10.5)
        .color(theme::MUTED);
    ui.scope(|ui| {
        let control_height = ui.spacing().interact_size.y;
        ui.spacing_mut().interact_size.y = 18.0;
        ui.spacing_mut().item_spacing.y = 4.0;
        egui::CollapsingHeader::new(caption)
            .id_salt(id)
            .default_open(default_open)
            .show_unindented(ui, |ui| {
                ui.spacing_mut().interact_size.y = control_height;
                card(ui, add_contents);
            });
    });
}

/// Flat raised card across the available width.
pub fn card(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui)) {
    Frame::new()
        .fill(theme::RAISED)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(theme::RADIUS)
        .inner_margin(Margin::same(8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            add_contents(ui);
        });
}

/// A slider that leaves room for its value, so the row never exceeds the available width. `name`
/// is what screen readers announce.
pub fn slider(ui: &mut Ui, name: &str, slider: egui::Slider<'_>) -> Response {
    ui.scope(|ui| {
        ui.spacing_mut().slider_width = (ui.available_width() - 92.0).max(40.0);
        ui.add(slider)
    })
    .inner
    .accessible_name(name)
}

/// A checkbox whose empty box stands out from the surface behind it.
pub fn checkbox(ui: &mut Ui, checked: &mut bool, label: &str) -> Response {
    ui.scope(|ui| {
        let widgets = &mut ui.visuals_mut().widgets;
        widgets.inactive.bg_fill = theme::WELL;
        widgets.inactive.bg_stroke = Stroke::new(1.0, theme::BORDER_STRONG);
        widgets.hovered.bg_stroke = Stroke::new(1.0, theme::BORDER_STRONG);
        for state in [
            &mut widgets.inactive,
            &mut widgets.hovered,
            &mut widgets.active,
        ] {
            state.corner_radius = egui::CornerRadius::same(3);
        }
        ui.checkbox(checked, label)
    })
    .inner
}

/// A selectable tool with its shortcut in a keycap. `name` is what screen readers announce.
pub fn tool_button(
    ui: &mut Ui,
    label: &str,
    key: &str,
    name: &str,
    selected: bool,
    width: f32,
) -> Response {
    let (rect, response) = ui.allocate_exact_size(vec2(width, 28.0), Sense::click());
    response.widget_info(|| WidgetInfo::selected(Role::Button, ui.is_enabled(), selected, name));
    let (fill, border, fg) = if selected {
        (theme::SELECTED, theme::BORDER_STRONG, theme::TEXT)
    } else if response.hovered() {
        (theme::HOVERED, theme::BORDER, theme::TEXT)
    } else {
        (theme::CONTROL, theme::BORDER_SUBTLE, theme::TEXT)
    };
    let painter = ui.painter();
    painter.rect(
        rect,
        theme::RADIUS_SM,
        fill,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    focus_ring(ui, &response, theme::RADIUS_SM);
    let key = painter.layout_no_wrap(key.into(), FontId::monospace(10.0), theme::MUTED);
    let key_rect = Rect::from_center_size(
        pos2(
            rect.right() - 5.0 - (key.size().x + 8.0).max(17.0) * 0.5,
            rect.center().y,
        ),
        vec2((key.size().x + 8.0).max(17.0), 17.0),
    );
    painter.rect(
        key_rect,
        3.0,
        theme::WELL,
        Stroke::new(1.0, theme::BORDER),
        StrokeKind::Inside,
    );
    painter.galley(key_rect.center() - key.size() * 0.5, key, theme::MUTED);
    let mut job =
        egui::text::LayoutJob::simple_singleline(label.into(), FontId::proportional(12.0), fg);
    job.wrap = egui::text::TextWrapping::truncate_at_width(
        (key_rect.left() - rect.left() - 12.0).max(8.0),
    );
    let galley = painter.layout_job(job);
    painter.galley(
        pos2(rect.left() + 8.0, rect.center().y - galley.size().y * 0.5),
        galley,
        fg,
    );
    response
}

/// A translucent chip with a short text at the top right of the viewport.
pub fn overlay_chip(painter: &Painter, top_right: Pos2, text: String, color: Color32) {
    let galley = painter.layout_no_wrap(text, FontId::proportional(12.5), color);
    let size = galley.size() + vec2(16.0, 9.0);
    let rect = Rect::from_min_size(top_right - vec2(size.x, 0.0), size);
    painter.rect(
        rect,
        theme::RADIUS_SM,
        theme::OVERLAY_BG,
        Stroke::new(1.0, theme::OVERLAY_BORDER),
        StrokeKind::Inside,
    );
    painter.galley(rect.center() - galley.size() * 0.5, galley, color);
}

/// The translucent frame of panels that float over the viewport.
pub fn overlay_frame() -> Frame {
    Frame::new()
        .fill(theme::OVERLAY_BG)
        .stroke(Stroke::new(1.0, theme::OVERLAY_BORDER))
        .corner_radius(theme::RADIUS)
        .inner_margin(Margin::same(10))
}

fn keycap(ui: &mut Ui, text: &str) {
    let galley = ui
        .painter()
        .layout_no_wrap(text.into(), FontId::monospace(10.5), theme::TEXT);
    let size = vec2((galley.size().x + 12.0).max(20.0), 20.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::hover());
    response.widget_info(|| WidgetInfo::labeled(Role::Label, true, text));
    ui.painter().rect(
        rect,
        theme::RADIUS_SM,
        theme::WELL,
        Stroke::new(1.0, theme::BORDER),
        StrokeKind::Inside,
    );
    ui.painter()
        .galley(rect.center() - galley.size() * 0.5, galley, theme::TEXT);
}

/// A caption and below it what can be done, each with its keys at the right.
pub fn shortcut_group(ui: &mut Ui, title: &str, rows: &[(&str, Vec<String>)]) {
    ui.spacing_mut().item_spacing.y = 4.0;
    ui.spacing_mut().interact_size.y = 20.0;
    section_label(ui, title);
    for (action, keys) in rows {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(*action)
                    .size(12.0)
                    .color(theme::TEXT_SECONDARY),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for key in keys.iter().rev() {
                    keycap(ui, key);
                }
            });
        });
    }
}

/// Muted wrappable note label.
pub fn note(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).size(11.5).color(theme::MUTED));
}

/// Muted line of measurements in monospace digits.
pub fn readout(ui: &mut Ui, text: &str) {
    ui.label(
        RichText::new(text)
            .font(FontId::monospace(11.0))
            .color(theme::MUTED),
    );
}

/// Error pill with a leading icon; long text is cut and shown in full as a tooltip.
pub fn error_pill(ui: &mut Ui, text: &str) -> Response {
    let (fg, bg, border) = (theme::ERROR, theme::ERROR_BG, theme::ERROR_BORDER);
    let max_width = ui.available_width().clamp(80.0, 420.0);
    let mut job =
        egui::text::LayoutJob::simple_singleline(text.into(), FontId::proportional(11.5), fg);
    job.wrap = egui::text::TextWrapping::truncate_at_width((max_width - 26.0).max(40.0));
    let galley = ui.painter().layout_job(job);
    let width = (galley.size().x + 26.0).min(max_width);
    let (rect, response) = ui.allocate_exact_size(vec2(width, 20.0), Sense::hover());
    response.widget_info(|| WidgetInfo::labeled(Role::Label, true, text));
    let painter = ui.painter();
    painter.rect(
        rect,
        theme::RADIUS_SM,
        bg,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    paint_icon(
        painter,
        Rect::from_center_size(pos2(rect.left() + 10.0, rect.center().y), Vec2::splat(11.0)),
        Icon::AlertCircle,
        fg,
    );
    painter.galley(
        pos2(rect.left() + 19.0, rect.center().y - galley.size().y * 0.5),
        galley,
        fg,
    );
    response.on_hover_text(text)
}

/// The raised card of empty and loading screens.
pub fn card_frame() -> Frame {
    Frame::new()
        .fill(theme::RAISED)
        .stroke(Stroke::new(1.0, theme::BORDER))
        .corner_radius(theme::RADIUS)
        .inner_margin(Margin::symmetric(28, 24))
}

/// Dims the window and says what a drop will do while files hover over it.
pub fn drop_overlay(ctx: &egui::Context, text: &str) {
    if ctx.input(|input| input.raw.hovered_files.is_empty()) {
        return;
    }
    let layer = egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("drop_overlay"));
    let painter = ctx.layer_painter(layer);
    let screen = ctx.content_rect();
    painter.rect_filled(
        screen,
        0.0,
        Color32::from_rgba_unmultiplied(13, 15, 19, 214),
    );
    let card = Align2::CENTER_CENTER.align_size_within_rect(vec2(320.0, 148.0), screen);
    painter.rect(
        card,
        theme::RADIUS,
        theme::RAISED,
        Stroke::new(2.0, theme::BORDER_STRONG),
        StrokeKind::Inside,
    );
    paint_icon(
        &painter,
        Rect::from_center_size(card.center() - vec2(0.0, 22.0), Vec2::splat(32.0)),
        Icon::FolderOpen,
        theme::TEXT,
    );
    painter.text(
        card.center() + vec2(0.0, 20.0),
        Align2::CENTER_CENTER,
        text,
        FontId::proportional(16.0),
        theme::TEXT,
    );
}

/// The frame of modal dialogs.
fn dialog_frame() -> Frame {
    Frame::new()
        .fill(theme::RAISED)
        .stroke(Stroke::new(1.0, theme::BORDER))
        .corner_radius(theme::RADIUS)
        .inner_margin(18.0)
}

/// Blocks the window while something outside it needs an answer. It cannot be dismissed.
pub fn waiting_modal(ctx: &egui::Context, title: &str, message: &str) {
    egui::Modal::new(egui::Id::unique("waiting_modal"))
        .backdrop_color(Color32::from_black_alpha(156))
        .frame(dialog_frame())
        .show(ctx, |ui| {
            ui.label(RichText::new(title).size(15.5).color(theme::TEXT));
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.add(egui::Spinner::new().color(theme::TEXT_SECONDARY));
                ui.label(RichText::new(message).color(theme::TEXT_SECONDARY));
            });
        });
}

/// What happened in a modal dialog.
pub struct ModalResponse {
    /// The footer button that was clicked.
    pub clicked: Option<usize>,
    /// The dialog was dismissed: close button, Esc or a click on the backdrop.
    pub dismissed: bool,
}

/// Shows a modal dialog: a dimmed backdrop, a title with a close button, a hairline, the body and
/// `buttons`, if any, at the bottom right.
pub fn modal(
    ctx: &egui::Context,
    title: &str,
    width: f32,
    buttons: &[(&str, Kind)],
    body: impl FnOnce(&mut Ui),
) -> ModalResponse {
    let mut close = false;
    let mut clicked = None;
    let modal = egui::Modal::new(egui::Id::unique(("modal", title)))
        .backdrop_color(Color32::from_black_alpha(156))
        .frame(dialog_frame())
        .show(ctx, |ui| {
            ui.set_width(width.min(ctx.content_rect().width() - 40.0));
            ui.horizontal(|ui| {
                ui.label(RichText::new(title).size(15.5).color(theme::TEXT));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if icon_button(ui, Icon::Close, "Close", true, "Close (Esc)").clicked() {
                        close = true;
                    }
                });
            });
            ui.add_space(10.0);
            hairline(ui);
            ui.add_space(12.0);
            body(ui);
            if buttons.is_empty() {
                return;
            }
            ui.add_space(theme::SPACING_LG);
            ui.horizontal(|ui| {
                let gap = theme::SPACING;
                let total: f32 = buttons
                    .iter()
                    .map(|&(label, kind)| Button::new(label, kind).width(ui) + gap)
                    .sum::<f32>()
                    - gap;
                ui.spacing_mut().item_spacing.x = 0.0;
                ui.add_space((ui.available_width() - total).max(0.0));
                for (index, &(label, kind)) in buttons.iter().enumerate() {
                    if index > 0 {
                        ui.add_space(gap);
                    }
                    if Button::new(label, kind).show(ui).clicked() {
                        clicked = Some(index);
                    }
                }
            });
        });
    let dismissed = close || modal.should_close();
    ModalResponse { clicked, dismissed }
}
