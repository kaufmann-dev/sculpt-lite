//! The looks of the viewport: colors and lights that suit different kinds of models.

use eframe::egui::Color32;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Look {
    #[default]
    Studio,
    Clay,
    Light,
    Relief,
    Normals,
}

/// A light that turns with the camera, so that it never leaves a side in the dark.
#[derive(Clone, Copy, Debug)]
pub struct Light {
    /// Where the light comes from: right, up, and toward the viewer.
    pub direction: [f32; 3],
    pub strength: f32,
    /// How far the light reaches around the shape.
    pub wrap: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Style {
    pub background: Color32,
    pub surface: Color32,
    pub mask: Color32,
    pub wire: Color32,
    pub key: Light,
    pub fill: Light,
    /// The light from everywhere, for surfaces that face down and up.
    pub ambient: [f32; 2],
    /// How much edges and creases are darkened.
    pub curvature: f32,
    pub highlight: f32,
    /// Lightens the silhouette, or darkens it if negative.
    pub rim: f32,
    /// Colors the surface by its direction instead of using `surface`.
    pub color_by_direction: bool,
}

impl Look {
    pub const ALL: [Self; 5] = [
        Self::Studio,
        Self::Clay,
        Self::Light,
        Self::Relief,
        Self::Normals,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Studio => "Studio",
            Self::Clay => "Clay",
            Self::Light => "Light",
            Self::Relief => "Relief",
            Self::Normals => "Normals",
        }
    }

    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Studio => "Neutral grey with soft light",
            Self::Clay => "Warm and matte, with blue masks",
            Self::Light => "Light model on a light background",
            Self::Relief => "Light from the side that shows scratches and shallow detail",
            Self::Normals => "Colored by direction, readable for any shape",
        }
    }

    #[must_use]
    pub fn next(self) -> Self {
        Self::ALL[(self as usize + 1) % Self::ALL.len()]
    }

    #[must_use]
    pub const fn style(self) -> Style {
        const STUDIO: Style = Style {
            background: crate::theme::WELL,
            surface: Color32::from_rgb(122, 130, 140),
            mask: Color32::from_rgb(199, 31, 14),
            wire: Color32::from_rgb(14, 17, 21),
            key: Light {
                direction: [-0.42, 0.52, 0.78],
                strength: 0.46,
                wrap: 0.30,
            },
            fill: Light {
                direction: [0.62, -0.12, 0.48],
                strength: 0.15,
                wrap: 0.55,
            },
            ambient: [0.34, 0.45],
            curvature: 0.10,
            highlight: 0.055,
            rim: 0.025,
            color_by_direction: false,
        };
        match self {
            Self::Studio => STUDIO,
            Self::Clay => Style {
                background: Color32::from_rgb(24, 20, 18),
                surface: Color32::from_rgb(205, 142, 108),
                mask: Color32::from_rgb(38, 92, 190),
                wire: Color32::from_rgb(58, 34, 24),
                key: Light {
                    direction: [-0.50, 0.62, 0.62],
                    strength: 0.62,
                    wrap: 0.22,
                },
                ambient: [0.24, 0.36],
                curvature: 0.16,
                highlight: 0.0,
                rim: 0.05,
                ..STUDIO
            },
            Self::Light => Style {
                background: Color32::from_rgb(205, 210, 217),
                surface: Color32::from_rgb(240, 241, 243),
                mask: Color32::from_rgb(214, 62, 40),
                wire: Color32::from_rgb(112, 120, 134),
                key: Light {
                    direction: [-0.42, 0.66, 0.62],
                    strength: 0.48,
                    wrap: 0.15,
                },
                ambient: [0.46, 0.56],
                curvature: 0.22,
                highlight: 0.0,
                rim: -0.30,
                ..STUDIO
            },
            Self::Relief => Style {
                background: Color32::from_rgb(10, 11, 13),
                surface: Color32::from_rgb(205, 202, 196),
                mask: Color32::from_rgb(199, 52, 30),
                wire: Color32::from_rgb(30, 32, 36),
                key: Light {
                    direction: [-0.88, 0.42, 0.24],
                    strength: 0.95,
                    wrap: 0.05,
                },
                fill: Light {
                    direction: [0.80, -0.20, 0.55],
                    strength: 0.12,
                    wrap: 0.20,
                },
                ambient: [0.07, 0.12],
                curvature: 0.30,
                highlight: 0.0,
                rim: 0.0,
                ..STUDIO
            },
            Self::Normals => Style {
                background: Color32::from_rgb(18, 19, 24),
                mask: Color32::from_rgb(24, 25, 30),
                wire: Color32::from_rgb(20, 22, 28),
                ambient: [0.62, 0.66],
                key: Light {
                    strength: 0.34,
                    ..STUDIO.key
                },
                fill: Light {
                    strength: 0.06,
                    ..STUDIO.fill
                },
                highlight: 0.0,
                rim: 0.0,
                color_by_direction: true,
                ..STUDIO
            },
        }
    }
}
