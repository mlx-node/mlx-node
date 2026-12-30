#nullable enable

using System;
using System.Collections.Generic;
using System.Globalization;
using Microsoft.UI.Xaml.Media;
using Windows.Foundation;

namespace LegatoWin.Design;

/// <summary>
/// An icon definition on a 24x24 grid: stroked line paths and filled solid paths.
/// </summary>
public sealed record IconArt(string[] Lines, string[] Solids)
{
    public static readonly string[] Empty = Array.Empty<string>();
}

/// <summary>
/// 1:1 port of all custom Legato icons and Lucide 1.70 icons from Shared/IconTable.swift,
/// plus SVG/circle-shorthand parsing into WinUI PathGeometry and standard SVG path strings.
/// </summary>
public static class IconTable
{
    public const double Grid = 24.0;
    public const double DefaultStrokeWidth = 1.75;
    public const double SolidEdgeStrokeWidth = 0.9;

    /// <summary>
    /// Symbols that mirror horizontally in right-to-left layouts.
    /// </summary>
    public static readonly HashSet<string> Mirrored =
    [
        "chevron.forward", "chevron.backward", "arrow.forward", "arrow.up.forward",
        "arrow.turn.down.right", "arrow.uturn.backward", "text.alignleft",
        "text.justify.leading", "text.quote", "list.bullet", "list.number", "checklist",
    ];

    /// <summary>
    /// Alternate SF Symbol names mapped to their canonical drawing.
    /// </summary>
    public static readonly Dictionary<string, string> Same = new(StringComparer.Ordinal)
    {
        ["doc.on.doc"] = "square.on.square",
        ["rectangle.split.3x1"] = "rectangle.split.2x1",
        ["slider.horizontal.3"] = "gearshape",
    };

    /// <summary>
    /// Custom Legato icons (45 symbols).
    /// </summary>
    public static readonly Dictionary<string, IconArt> Own = new(StringComparer.Ordinal)
    {
        ["wand.and.stars"] = new(
            IconArt.Empty,
            [
                "M12 2.4Q13 7.9 18.6 9Q13 10.1 12 15.6Q11 10.1 5.4 9Q11 7.9 12 2.4Z",
                "M4.5 18.9Q12 24 19.5 18.9Q12 21.1 4.5 18.9Z",
            ]),
        ["text.magnifyingglass"] = new(
            ["M5.6 9.6L10 14L18.6 4.8"],
            ["M4.5 18.9Q12 24 19.5 18.9Q12 21.1 4.5 18.9Z"]),
        ["arrow.down.right.and.arrow.up.left"] = new(
            ["M2.8 12H8M5.4 9L8.2 12L5.4 15", "M21.2 12H16M18.6 9L15.8 12L18.6 15"],
            ["o 12 12 2.1"]),
        ["face.smiling"] = new(
            ["o 12 12 9"],
            ["o 8.7 9.8 1.35", "o 15.3 9.8 1.35", "M7 13.6Q12 19.8 17 13.6Q12 16.6 7 13.6Z"]),
        ["briefcase"] = new(
            [
                "M6.4 7.6H17.6A2.9 2.9 0 0 1 20.5 10.5V16.6A2.9 2.9 0 0 1 17.6 19.5H6.4A2.9 2.9 0 0 1 3.5 16.6V10.5A2.9 2.9 0 0 1 6.4 7.6Z",
                "M8.6 7.6V6.2A2 2 0 0 1 10.6 4.2H13.4A2 2 0 0 1 15.4 6.2V7.6",
                "M3.5 12.6H9.8M14.2 12.6H20.5",
            ],
            ["o 12 13 2"]),
        ["bolt"] = new(
            IconArt.Empty,
            [
                "M13.4 2.9L5.2 13.1A0.7 0.7 0 0 0 5.8 14.3H10.9L9.6 20.6A0.6 0.6 0 0 0 10.7 21.1L18.8 10.9A0.7 0.7 0 0 0 18.2 9.7H13.1L14.5 3.4A0.6 0.6 0 0 0 13.4 2.9Z",
            ]),
        ["text.alignleft"] = new(
            ["M4 6.2H20", "M4 12H13"],
            ["o 6 17.9 2.2"]),
        ["list.bullet.rectangle"] = new(
            ["M7 11.8L15 3.8A2.1 2.1 0 0 1 18 3.8L18.5 4.3A2.1 2.1 0 0 1 18.5 7.3L10.5 15.3L6 16.3Z"],
            ["M4.5 18.9Q12 24 19.5 18.9Q12 21.1 4.5 18.9Z"]),
        ["translate"] = new(
            [
                "M2.8 7.4H13.8",
                "M11.2 7.4C10.2 11.4 7.4 14.2 3.6 15.6",
                "M5.6 7.4C6.4 10.4 8.4 12.6 10.8 13.8",
                "M12.4 20.8L16.7 11.2L21 20.8",
                "M13.9 17.6H19.5",
            ],
            ["o 8.3 3.9 1.55"]),
        ["waveform"] = new(
            ["M11.4 17.2V3.6C12 7 17.4 7.2 17.4 12.4"],
            ["o 8.2 17.2 3.4"]),
        ["lightbulb"] = new(
            ["M9 17.6V16.4C9 14.6 6 13.4 6 9.6A6 6 0 0 1 18 9.6C18 13.4 15 14.6 15 16.4V17.6Z"],
            ["o 12 9.6 1.9", "M8.8 20.4Q12 23.2 15.2 20.4Q12 21.4 8.8 20.4Z"]),
        ["character.book.closed"] = new(
            ["M5 18.7V5.8A2.8 2.8 0 0 1 7.8 3H19V21H7.3A2.3 2.3 0 0 1 7.3 16.4H19"],
            ["o 12 9.7 2.2"]),
        ["clock.arrow.circlepath"] = new(
            ["M3.6 12A8.4 8.4 0 1 0 6.2 5.9L3.6 8.4", "M3.6 3.9V8.4H8.1", "M12 12V7.4"],
            ["o 12 12 1.7"]),
        ["pin"] = new(
            ["M8.6 3.4H15.4", "M9.7 3.4V9.2L6.4 13.4V15H17.6V13.4L14.3 9.2V3.4", "M12 15V20.8"],
            IconArt.Empty),
        ["pin.fill"] = new(
            ["M8.6 3.4H15.4", "M9.7 3.4V9.2L6.4 13.4V15H17.6V13.4L14.3 9.2V3.4", "M12 15V20.8"],
            ["M9.7 3.4V9.2L6.4 13.4V15H17.6V13.4L14.3 9.2V3.4Z"]),
        ["app.dashed"] = new(
            [
                "M3.5 8V7.7A4.2 4.2 0 0 1 7.7 3.5H8",
                "M16 3.5H16.3A4.2 4.2 0 0 1 20.5 7.7V8",
                "M20.5 16V16.3A4.2 4.2 0 0 1 16.3 20.5H16",
                "M8 20.5H7.7A4.2 4.2 0 0 1 3.5 16.3V16",
                "M11.4 3.5H12.6M20.5 11.4V12.6M11.4 20.5H12.6M3.5 11.4V12.6",
            ],
            ["o 12 12 2.1"]),
        ["building"] = new(
            [
                "M3.4 20.5H20.6",
                "M6 20.5V5.9A2.4 2.4 0 0 1 8.4 3.5H15.6A2.4 2.4 0 0 1 18 5.9V20.5",
                "M9.6 7.9H14.4M9.6 11.8H14.4",
            ],
            ["M10.2 20.5V17.4A1.8 1.8 0 0 1 13.8 17.4V20.5Z"]),
        ["ferry"] = new(
            ["M6.8 13.4V9.9A1.5 1.5 0 0 1 8.3 8.4H15.7A1.5 1.5 0 0 1 17.2 9.9V13.4", "M12 8.4V4.2H14.6"],
            ["M3.2 13.4H20.8L18.7 18.4A2.2 2.2 0 0 1 16.7 19.8H7.3A2.2 2.2 0 0 1 5.3 18.4Z"]),
        ["cursorarrow"] = new(
            IconArt.Empty,
            ["M6.4 3.6V17.8L10 14.5L12.4 20.1L14.9 19L12.5 13.6H17.2Z"]),
        ["text.cursor"] = new(
            [
                "M8.4 3.4Q12 3.4 12 6.4Q12 3.4 15.6 3.4",
                "M8.4 20.6Q12 20.6 12 17.6Q12 20.6 15.6 20.6",
                "M12 6.4V17.6",
            ],
            IconArt.Empty),
        ["network"] = new(
            [
                "M12 8V12",
                "M5.8 15.6V14A2 2 0 0 1 7.8 12H16.2A2 2 0 0 1 18.2 14V15.6",
                "o 5.8 18 2.4",
                "o 18.2 18 2.4",
            ],
            ["o 12 5.6 2.4"]),
        ["minus"] = new(["M6 12H18"], IconArt.Empty),
        ["chevron.up.chevron.down"] = new(["M8 9.4L12 5.4L16 9.4", "M8 14.6L12 18.6L16 14.6"], IconArt.Empty),
        ["xmark"] = new(["M6 6L18 18", "M18 6L6 18"], IconArt.Empty),
        ["speaker.wave.2"] = new(
            ["M15.6 9.2A4 4 0 0 1 15.6 14.8", "M18.4 6.4A7.9 7.9 0 0 1 18.4 17.6"],
            [
                "M3.6 10.1V13.9A0.9 0.9 0 0 0 4.5 14.8H7L10.7 18.1A0.7 0.7 0 0 0 11.9 17.6V6.4A0.7 0.7 0 0 0 10.7 5.9L7 9.2H4.5A0.9 0.9 0 0 0 3.6 10.1Z",
            ]),
        ["stop.circle"] = new(
            ["o 12 12 9"],
            [
                "M10.2 8.4H13.8A1.8 1.8 0 0 1 15.6 10.2V13.8A1.8 1.8 0 0 1 13.8 15.6H10.2A1.8 1.8 0 0 1 8.4 13.8V10.2A1.8 1.8 0 0 1 10.2 8.4Z",
            ]),
        ["square.on.square"] = new(
            [
                "M11.4 8.6H17.6A2.8 2.8 0 0 1 20.4 11.4V17.6A2.8 2.8 0 0 1 17.6 20.4H11.4A2.8 2.8 0 0 1 8.6 17.6V11.4A2.8 2.8 0 0 1 11.4 8.6Z",
                "M15.2 5.2A2.8 2.8 0 0 0 12.6 3.6H6.4A2.8 2.8 0 0 0 3.6 6.4V12.6A2.8 2.8 0 0 0 5.2 15.2",
            ],
            IconArt.Empty),
        ["checkmark"] = new(["M5 12.6L9.6 17.2L19 7.4"], IconArt.Empty),
        ["arrow.clockwise"] = new(["M20.4 12A8.4 8.4 0 1 1 17.8 5.9L20.4 8.4", "M20.4 3.9V8.4H15.9"], IconArt.Empty),
        ["plus.forwardslash.minus"] = new(["M12 4V13", "M7.5 8.5H16.5", "M7.5 18.8H16.5"], IconArt.Empty),
        ["text.justify.leading"] = new(["M4 6.2H20", "M4 12H20", "M4 17.8H13"], IconArt.Empty),
        ["rectangle.split.2x1"] = new(
            [
                "M5.9 4.6H8.1A2.4 2.4 0 0 1 10.5 7V17A2.4 2.4 0 0 1 8.1 19.4H5.9A2.4 2.4 0 0 1 3.5 17V7A2.4 2.4 0 0 1 5.9 4.6Z",
                "M15.9 4.6H18.1A2.4 2.4 0 0 1 20.5 7V17A2.4 2.4 0 0 1 18.1 19.4H15.9A2.4 2.4 0 0 1 13.5 17V7A2.4 2.4 0 0 1 15.9 4.6Z",
            ],
            [
                "M15.9 4.6H18.1A2.4 2.4 0 0 1 20.5 7V17A2.4 2.4 0 0 1 18.1 19.4H15.9A2.4 2.4 0 0 1 13.5 17V7A2.4 2.4 0 0 1 15.9 4.6Z",
            ]),
        ["text.viewfinder"] = new(
            [
                "M3.6 8V6.4A2.8 2.8 0 0 1 6.4 3.6H8",
                "M16 3.6H17.6A2.8 2.8 0 0 1 20.4 6.4V8",
                "M20.4 16V17.6A2.8 2.8 0 0 1 17.6 20.4H16",
                "M8 20.4H6.4A2.8 2.8 0 0 1 3.6 17.6V16",
                "M8 9.8H16",
                "M8 14.2H12.6",
            ],
            IconArt.Empty),
        ["arrow.left.arrow.right"] = new(
            ["M7.4 4.6L4 8L7.4 11.4", "M4 8H19", "M16.6 12.6L20 16L16.6 19.4", "M20 16H5"],
            IconArt.Empty),
        ["arrow.up"] = new(["M12 19.2V5", "M6 10.8L12 4.8L18 10.8"], IconArt.Empty),
        ["desktopcomputer"] = new(
            [
                "M5.8 4.2H18.2A2.8 2.8 0 0 1 21 7V13.6A2.8 2.8 0 0 1 18.2 16.4H5.8A2.8 2.8 0 0 1 3 13.6V7A2.8 2.8 0 0 1 5.8 4.2Z",
                "M8.4 20.2H15.6",
            ],
            IconArt.Empty),
        ["cloud"] = new(["M7.2 18.8A4.5 4.5 0 0 1 6.7 9.9A6 6 0 0 1 18.2 11A3.9 3.9 0 0 1 17.3 18.8Z"], IconArt.Empty),
        ["ellipsis"] = new(IconArt.Empty, ["o 5.6 12 1.55", "o 12 12 1.55", "o 18.4 12 1.55"]),
        ["cpu"] = new(
            [
                "M9 6H15A3 3 0 0 1 18 9V15A3 3 0 0 1 15 18H9A3 3 0 0 1 6 15V9A3 3 0 0 1 9 6Z",
                "M9.4 6V3M14.6 6V3M9.4 21V18M14.6 21V18M6 9.4H3M6 14.6H3M21 9.4H18M21 14.6H18",
            ],
            ["o 12 12 2"]),
        ["capsule"] = new(
            ["M7.6 7.2H16.4A4.8 4.8 0 0 1 16.4 16.8H7.6A4.8 4.8 0 0 1 7.6 7.2Z", "M12.4 12H16"],
            ["o 8.2 12 1.7"]),
        ["command"] = new(
            ["M15 6V18A3 3 0 1 0 18 15H6A3 3 0 1 0 9 18V6A3 3 0 1 0 6 9H18A3 3 0 1 0 15 6"],
            IconArt.Empty),
        ["circle.grid.2x1.right.filled"] = new(
            ["o 6.4 9.6 2.9"],
            ["o 17.6 9.6 3.6", "M4.5 18.9Q12 24 19.5 18.9Q12 21.1 4.5 18.9Z"]),
        ["globe"] = new(
            ["o 12 12 9", "M3 12H21", "M12 3C16.8 8 16.8 16 12 21C7.2 16 7.2 8 12 3"],
            IconArt.Empty),
        ["textformat"] = new(
            ["M3.1 15.2L7.2 4.1L11.3 15.2M4.5 11.7H9.9", "o 17 12.1 3.1", "M20.2 8.8V15.3"],
            ["M4.5 18.9Q12 24 19.5 18.9Q12 21.1 4.5 18.9Z"]),
        ["square.grid.2x2"] = new(
            [
                "M5.4 3.6H8.4A1.8 1.8 0 0 1 10.2 5.4V8.4A1.8 1.8 0 0 1 8.4 10.2H5.4A1.8 1.8 0 0 1 3.6 8.4V5.4A1.8 1.8 0 0 1 5.4 3.6Z",
                "M5.4 13.8H8.4A1.8 1.8 0 0 1 10.2 15.6V18.6A1.8 1.8 0 0 1 8.4 20.4H5.4A1.8 1.8 0 0 1 3.6 18.6V15.6A1.8 1.8 0 0 1 5.4 13.8Z",
                "M15.6 13.8H18.6A1.8 1.8 0 0 1 20.4 15.6V18.6A1.8 1.8 0 0 1 18.6 20.4H15.6A1.8 1.8 0 0 1 13.8 18.6V15.6A1.8 1.8 0 0 1 15.6 13.8Z",
            ],
            ["o 17.1 6.9 4.1"]),
        ["shield"] = new(
            ["M12 3L19 5.6V11.4C19 16 16.2 19.2 12 21C7.8 19.2 5 16 5 11.4V5.6Z"],
            ["o 12 11.4 2.2"]),
        ["gearshape"] = new(
            ["M3.4 7.8H20.6", "M3.4 16.2H20.6"],
            ["o 15.3 7.8 3.4", "o 8.7 16.2 3.4"]),
        ["stop.fill"] = new(
            IconArt.Empty,
            [
                "M8.2 5.6H15.8A2.6 2.6 0 0 1 18.4 8.2V15.8A2.6 2.6 0 0 1 15.8 18.4H8.2A2.6 2.6 0 0 1 5.6 15.8V8.2A2.6 2.6 0 0 1 8.2 5.6Z",
            ]),
        ["play.fill"] = new(
            IconArt.Empty,
            ["M8 5.6A1 1 0 0 1 9.5 4.7L19 11.1A1 1 0 0 1 19 12.9L9.5 19.3A1 1 0 0 1 8 18.4Z"]),
    };

    /// <summary>
    /// Lucide 1.70 icons (52 symbols, ISC license in Assets/Licenses/Lucide-ISC.txt).
    /// </summary>
    public static readonly Dictionary<string, IconArt> Lucide = new(StringComparer.Ordinal)
    {
        ["sparkles"] = new(
            [
                "M11.02 2.81A1 1 0 0 1 12.98 2.81L14.03 8.37A2 2 0 0 0 15.63 9.97L21.19 11.02A1 1 0 0 1 21.19 12.98L15.63 14.03A2 2 0 0 0 14.03 15.63L12.98 21.19A1 1 0 0 1 11.02 21.19L9.97 15.63A2 2 0 0 0 8.37 14.03L2.81 12.98A1 1 0 0 1 2.81 11.02L8.37 9.97A2 2 0 0 0 9.97 8.37Z",
                "M20 2V6", "M22 4H18", "o 4 20 2",
            ],
            IconArt.Empty),
        ["pencil"] = new(
            [
                "M21.17 6.81A1 1 0 0 0 17.19 2.83L3.84 16.17A2 2 0 0 0 3.34 17L2.02 21.36A0.5 0.5 0 0 0 2.64 21.98L7 20.66A2 2 0 0 0 7.83 20.16Z",
                "M15 5L19 9",
            ],
            IconArt.Empty),
        ["pencil.and.scribble"] = new(
            [
                "M21 17L18.84 15.13A0.5 0.5 0 0 0 18 15.5V16A1 1 0 0 1 17 17H15A1 1 0 0 1 14 16C14 13.46 10.01 12.03 5.5 12A1 1 0 0 0 5.5 17C9.65 17 10.25 5.71 11.21 3.5A2.5 2.5 0 1 1 14.52 6.78",
                "M3 21H21",
            ],
            IconArt.Empty),
        ["highlighter"] = new(
            ["M9 11L3 17V20H12L15 17", "M22 12L17.4 16.6A2 2 0 0 1 14.6 16.6L9.4 11.4A2 2 0 0 1 9.4 8.6L14 4"],
            IconArt.Empty),
        ["eraser"] = new(
            [
                "M21 21H8A2 2 0 0 1 6.58 20.41L2.59 16.41A2 2 0 0 1 2.59 13.59L12.59 3.59A2 2 0 0 1 15.42 3.59L21.41 9.59A2 2 0 0 1 21.41 12.41L12.83 21",
                "M5.08 11.09L13.91 19.92",
            ],
            IconArt.Empty),
        ["scissors"] = new(["o 6 6 3", "M8.12 8.12L12 12", "M20 4L8.12 15.88", "o 6 18 3", "M14.8 14.8L20 20"], IconArt.Empty),
        ["text.quote"] = new(["M17 5H3", "M21 12H8", "M21 19H8", "M3 12V19"], IconArt.Empty),
        ["list.bullet"] = new(["M3 5H3.01", "M3 12H3.01", "M3 19H3.01", "M8 5H21", "M8 12H21", "M8 19H21"], IconArt.Empty),
        ["list.number"] = new(
            [
                "M11 5H21", "M11 12H21", "M11 19H21", "M4 4H5V9", "M4 9H6",
                "M6.5 20H3.4C3.4 19 6 18.07 6 16.5A1.5 1.5 0 0 0 3.4 15.48",
            ],
            IconArt.Empty),
        ["checklist"] = new(["M13 5H21", "M13 12H21", "M13 19H21", "M3 17L5 19L9 15", "M3 7L5 9L9 5"], IconArt.Empty),
        ["textformat.abc"] = new(
            [
                "o 7 12 3", "M10 9V15", "o 17 12 3", "M14 7V15",
                "M22 17V18C22 18.5 21.5 19 21 19H3C2.5 19 2 18.5 2 18V17",
            ],
            IconArt.Empty),
        ["book"] = new(
            [
                "M12 5V21",
                "M20 19A2 2 0 0 0 22 17V5A2 2 0 0 0 20 3L16 3A5 5 0 0 0 12 5A5 5 0 0 0 8 3H4A2 2 0 0 0 2 5V17A2 2 0 0 0 4 19H8A5 5 0 0 1 12 21A5 5 0 0 1 16 19Z",
            ],
            IconArt.Empty),
        ["graduationcap"] = new(
            [
                "M21.42 10.92A1 1 0 0 0 21.4 9.08L12.83 5.18A2 2 0 0 0 11.17 5.18L2.6 9.08A1 1 0 0 0 2.6 10.91L11.17 14.82A2 2 0 0 0 12.83 14.82Z",
                "M22 10V16", "M6 12.5V16C6 17.66 8.69 19 12 19C15.31 19 18 17.66 18 16V12.5",
            ],
            IconArt.Empty),
        ["building.2"] = new(
            [
                "M10 12H14", "M10 8H14", "M14 21V18A2 2 0 0 0 10 18V21",
                "M6 10H4A2 2 0 0 0 2 12V19A2 2 0 0 0 4 21H20A2 2 0 0 0 22 19V9A2 2 0 0 0 20 7H18",
                "M6 21V5A2 2 0 0 1 8 3H16A2 2 0 0 1 18 5V21",
            ],
            IconArt.Empty),
        ["person"] = new(["o 12 8 5", "M20 21A8 8 0 0 0 4 21"], IconArt.Empty),
        ["person.2"] = new(
            ["M18 21A8 8 0 0 0 2 21", "o 10 8 5", "M22 20C22 16.63 20 13.5 18 12A5 5 0 0 0 17.55 3.7"],
            IconArt.Empty),
        ["person.wave.2"] = new(
            [
                "M8.8 20V15.9L10.7 16.1A2.3 2.3 0 0 0 12.86 14V8.3A5.37 5.37 0 0 0 2 8.25C2 11.05 2.66 11.3 3 12.8A5.77 5.77 0 0 1 3.03 15.56L2 20",
                "M19.8 17.8A7.5 7.5 0 0 0 19.8 7.2",
                "M17 15A3.5 3.5 0 0 0 16.98 10.03",
            ],
            IconArt.Empty),
        ["bubble.left"] = new(
            [
                "M2.99 16.34A2 2 0 0 1 3.09 17.51L2.02 20.8A1 1 0 0 0 3.26 21.97L6.67 20.97A2 2 0 0 1 7.77 21.06A10 10 0 1 0 2.99 16.34",
            ],
            IconArt.Empty),
        ["bubble.left.and.bubble.right"] = new(
            [
                "M16 10A2 2 0 0 1 14 12H6.83A2 2 0 0 0 5.41 12.59L3.21 14.79A0.71 0.71 0 0 1 2 14.29V4A2 2 0 0 1 4 2H14A2 2 0 0 1 16 4Z",
                "M20 9A2 2 0 0 1 22 11V21.29A0.71 0.71 0 0 1 20.79 21.79L18.59 19.59A2 2 0 0 0 17.17 19H10A2 2 0 0 1 8 17V16",
            ],
            IconArt.Empty),
        ["envelope"] = new(
            [
                "M22 7L13.01 12.73A2 2 0 0 1 11 12.73L2 7",
                "M4 4H20A2 2 0 0 1 22 6V18A2 2 0 0 1 20 20H4A2 2 0 0 1 2 18V6A2 2 0 0 1 4 4Z",
            ],
            IconArt.Empty),
        ["paperplane"] = new(
            [
                "M14.54 21.69A0.5 0.5 0 0 0 15.47 21.66L21.97 2.66A0.5 0.5 0 0 0 21.34 2.03L2.34 8.53A0.5 0.5 0 0 0 2.31 9.46L10.24 12.64A2 2 0 0 1 11.36 13.75Z",
                "M21.85 2.15L10.91 13.09",
            ],
            IconArt.Empty),
        ["phone"] = new(
            [
                "M13.83 16.57A1 1 0 0 0 15.05 16.27L15.4 15.8A2 2 0 0 1 17 15H20A2 2 0 0 1 22 17V20A2 2 0 0 1 20 22A18 18 0 0 1 2 4A2 2 0 0 1 4 2H7A2 2 0 0 1 9 4V7A2 2 0 0 1 8.2 8.6L7.73 8.95A1 1 0 0 0 7.44 10.18A14 14 0 0 0 13.83 16.57",
            ],
            IconArt.Empty),
        ["heart"] = new(
            [
                "M2 9.5A5.5 5.5 0 0 1 11.59 5.82A0.56 0.56 0 0 0 12.41 5.82A5.49 5.49 0 0 1 22 9.5C22 11.79 20.5 13.5 19 15L13.51 20.31A2 2 0 0 1 10.51 20.33L5 15C3.5 13.5 2 11.8 2 9.5",
            ],
            IconArt.Empty),
        ["hand.thumbsup"] = new(
            [
                "M15 5.88L14 10H19.83A2 2 0 0 1 21.75 12.56L19.42 20.56A2 2 0 0 1 17.5 22H4A2 2 0 0 1 2 20V12A2 2 0 0 1 4 10H6.76A2 2 0 0 0 8.55 8.89L12 2A3.13 3.13 0 0 1 15 5.88Z",
                "M7 10V22",
            ],
            IconArt.Empty),
        ["hand.raised"] = new(
            [
                "M18 11V6A2 2 0 0 0 16 4A2 2 0 0 0 14 6",
                "M14 10V4A2 2 0 0 0 12 2A2 2 0 0 0 10 4V6",
                "M10 10.5V6A2 2 0 0 0 8 4A2 2 0 0 0 6 6V14",
                "M18 8A2 2 0 1 1 22 8V14A8 8 0 0 1 14 22H12C9.2 22 7.5 21.14 6.01 19.66L2.41 16.06A2 2 0 0 1 5.24 13.24L7 15",
            ],
            IconArt.Empty),
        ["hands.clap"] = new(
            [
                "M5.8 11.3L2 22L12.7 18.21", "M4 3H4.01", "M22 8H22.01", "M15 2H15.01", "M22 20H22.01",
                "M22 2L19.76 2.75A2.9 2.9 0 0 0 17.8 5.87C17.9 6.73 17.23 7.5 16.35 7.5H15.97C15.11 7.5 14.37 8.1 14.21 8.94L14 10",
                "M22 13L21.18 12.67C20.32 12.33 19.36 12.87 19.2 13.78C19.09 14.48 18.48 15 17.77 15H17",
                "M11 2L11.33 2.82C11.67 3.68 11.13 4.64 10.22 4.8C9.52 4.9 9 5.52 9 6.23V7",
                "M11 13C12.93 14.93 13.83 17.17 13 18C12.17 18.83 9.93 17.93 8 16C6.07 14.07 5.17 11.83 6 11C6.83 10.17 9.07 11.07 11 13Z",
            ],
            IconArt.Empty),
        ["flame"] = new(
            ["M12 3Q13 7 16 9.5Q19 12 19 15A1 1 0 0 1 5 15A5 5 0 0 1 6 12A1 1 0 0 0 11 12C11 10 9.5 9 9.5 7Q9.5 5 12 3"],
            IconArt.Empty),
        ["leaf"] = new(
            [
                "M11 20A10 10 0 0 0 21 10A25.9 25.9 0 0 0 19.96 2.72A1 1 0 0 0 18.21 2.39C15.83 5.5 13 5.5 9.8 6.1A7 7 0 0 0 11 20",
                "M2 21A5 5 0 0 1 4.91 16.46C7.61 15.21 8.35 15.24 11 13",
            ],
            IconArt.Empty),
        ["megaphone"] = new(
            [
                "M11 6A13 13 0 0 0 19.4 3.2A1 1 0 0 1 21 4V16A1 1 0 0 1 19.4 16.8A13 13 0 0 0 11 14H5A2 2 0 0 1 3 12V8A2 2 0 0 1 5 6Z",
                "M6 14A12 12 0 0 0 8.4 21.2A2 2 0 0 0 11.6 18.8A8 8 0 0 1 10 14",
                "M8 6V14",
            ],
            IconArt.Empty),
        ["questionmark.circle"] = new(
            ["o 12 12 10", "M9.09 9A3 3 0 0 1 14.92 10C14.92 12 11.92 13 11.92 13", "M12 17H12.01"],
            IconArt.Empty),
        ["exclamationmark.bubble"] = new(
            [
                "M2.99 16.34A2 2 0 0 1 3.09 17.51L2.02 20.8A1 1 0 0 0 3.26 21.97L6.67 20.97A2 2 0 0 1 7.77 21.06A10 10 0 1 0 2.99 16.34",
                "M12 8V12", "M12 16H12.01",
            ],
            IconArt.Empty),
        ["arrow.turn.down.right"] = new(["M15 10L20 15L15 20", "M4 4V11A4 4 0 0 0 8 15H20"], IconArt.Empty),
        ["calendar"] = new(
            [
                "M8 2V5", "M16 2V5",
                "M5 3H19A2 2 0 0 1 21 5V19A2 2 0 0 1 19 21H5A2 2 0 0 1 3 19V5A2 2 0 0 1 5 3Z",
                "M3 9H21",
            ],
            IconArt.Empty),
        ["clock"] = new(["o 12 12 10", "M12 6V12H16"], IconArt.Empty),
        ["cart"] = new(
            [
                "M2.05 2.05L3.15 2.02A1 1 0 0 1 4.16 2.84L6.85 17.18A1 1 0 0 0 7.83 18H18",
                "M4.56 5H21A1 1 0 0 1 21.98 6.2L20.95 12.43A2 2 0 0 1 18.96 14H6.25",
                "o 18 20 2", "o 8 20 2",
            ],
            IconArt.Empty),
        ["number"] = new(["M4 9L20 9", "M4 15L20 15", "M10 3L8 21", "M16 3L14 21"], IconArt.Empty),
        ["chevron.down"] = new(["M6 9L12 15L18 9"], IconArt.Empty),
        ["chevron.forward"] = new(["M9 18L15 12L9 6"], IconArt.Empty),
        ["chevron.backward"] = new(["M15 18L9 12L15 6"], IconArt.Empty),
        ["chevron.up"] = new(["M18 15L12 9L6 15"], IconArt.Empty),
        ["magnifyingglass"] = new(["M21 21L16.66 16.66", "o 11 11 8"], IconArt.Empty),
        ["plus"] = new(["M5 12H19", "M12 5V19"], IconArt.Empty),
        ["trash"] = new(
            [
                "M10 11V17", "M14 11V17",
                "M19 6V20A2 2 0 0 1 17 22H7A2 2 0 0 1 5 20V6",
                "M3 6H21",
                "M8 6V4A2 2 0 0 1 10 2H14A2 2 0 0 1 16 4V6",
            ],
            IconArt.Empty),
        ["xmark.circle"] = new(["o 12 12 10", "M15 9L9 15", "M9 9L15 15"], IconArt.Empty),
        ["info.circle"] = new(["o 12 12 10", "M12 16V12", "M12 8H12.01"], IconArt.Empty),
        ["checkmark.circle"] = new(["o 12 12 10", "M16 9L10.5 14.5L8 12"], IconArt.Empty),
        ["exclamationmark.triangle"] = new(
            [
                "M21.73 18L13.73 4A2 2 0 0 0 10.25 4L2.25 18A2 2 0 0 0 4 21H20A2 2 0 0 0 21.73 18",
                "M12 9V13", "M12 17H12.01",
            ],
            IconArt.Empty),
        ["plus.square.on.square"] = new(
            [
                "M15 12L15 18", "M12 15L18 15",
                "M10 8H20A2 2 0 0 1 22 10V20A2 2 0 0 1 20 22H10A2 2 0 0 1 8 20V10A2 2 0 0 1 10 8Z",
                "M4 16C2.9 16 2 15.1 2 14V4C2 2.9 2.9 2 4 2H14C15.1 2 16 2.9 16 4",
            ],
            IconArt.Empty),
        ["arrow.counterclockwise"] = new(["M3 12A9 9 0 1 0 12 3A9.75 9.75 0 0 0 5.26 5.74L3 8", "M3 3V8H8"], IconArt.Empty),
        ["arrow.up.forward"] = new(["M7 7H17V17", "M7 17L17 7"], IconArt.Empty),
        ["arrow.up.right"] = new(["M7 7H17V17", "M7 17L17 7"], IconArt.Empty),
        ["arrow.forward"] = new(["M5 12H19", "M12 5L19 12L12 19"], IconArt.Empty),
        ["arrow.down"] = new(["M12 5V19", "M19 12L12 19L5 12"], IconArt.Empty),
        ["line.3.horizontal"] = new(["o 12 9 1", "o 19 9 1", "o 5 9 1", "o 12 15 1", "o 19 15 1", "o 5 15 1"], IconArt.Empty),
        ["contextualmenu.and.cursorarrow"] = new(
            [
                "M12.03 12.68A0.5 0.5 0 0 1 12.68 12.03L21.68 15.53A0.5 0.5 0 0 1 21.65 16.48L18.2 17.55A1 1 0 0 0 17.54 18.21L16.48 21.65A0.5 0.5 0 0 1 15.53 21.68Z",
                "M21 11V5A2 2 0 0 0 19 3H5A2 2 0 0 0 3 5V19A2 2 0 0 0 5 21H11",
            ],
            IconArt.Empty),
        ["key"] = new(
            [
                "M2.59 17.41A2 2 0 0 0 2 18.83V21A1 1 0 0 0 3 22H6A1 1 0 0 0 7 21V20A1 1 0 0 1 8 19H9A1 1 0 0 0 10 18V17A1 1 0 0 1 11 16H11.17A2 2 0 0 0 12.59 15.41L13.4 14.6A6.5 6.5 0 1 0 9.4 10.6Z",
                "o 16.5 7.5 0.5",
            ],
            IconArt.Empty),
        ["link"] = new(
            [
                "M10 13A5 5 0 0 0 17.54 13.54L20.54 10.54A5 5 0 0 0 13.47 3.47L11.75 5.18",
                "M14 11A5 5 0 0 0 6.46 10.46L3.46 13.46A5 5 0 0 0 10.53 20.53L12.24 18.82",
            ],
            IconArt.Empty),
        ["eye"] = new(
            [
                "M2.06 12.35A1 1 0 0 1 2.06 11.65A10.75 10.75 0 0 1 21.94 11.65A1 1 0 0 1 21.94 12.35A10.75 10.75 0 0 1 2.06 12.35Z",
                "o 12 12 3",
            ],
            IconArt.Empty),
        ["arrow.uturn.backward"] = new(["M9 14L4 9L9 4", "M4 9H14.5A5.5 5.5 0 0 1 14.5 20H11"], IconArt.Empty),
        ["eye.slash"] = new(
            [
                "M10.73 5.08A10.74 10.74 0 0 1 21.94 11.65A1 1 0 0 1 21.94 12.35A10.75 10.75 0 0 1 20.49 14.84",
                "M14.08 14.16A3 3 0 0 1 9.84 9.92",
                "M17.48 17.5A10.75 10.75 0 0 1 2.06 12.35A1 1 0 0 1 2.06 11.65A10.75 10.75 0 0 1 6.51 6.51",
                "M2 2L22 22",
            ],
            IconArt.Empty),
        ["doc.text"] = new(
            [
                "M6 22A2 2 0 0 1 4 20V4A2 2 0 0 1 6 2H14A2.4 2.4 0 0 1 15.7 2.71L19.29 6.29A2.4 2.4 0 0 1 20 8V20A2 2 0 0 1 18 22Z",
                "M14 2V7A1 1 0 0 0 15 8H20", "M10 9H8", "M16 13H8", "M16 17H8",
            ],
            IconArt.Empty),
        ["doc.on.clipboard"] = new(
            [
                "M9 2H15A1 1 0 0 1 16 3V5A1 1 0 0 1 15 6H9A1 1 0 0 1 8 5V3A1 1 0 0 1 9 2Z",
                "M16 4H18A2 2 0 0 1 20 6V20A2 2 0 0 1 18 22H6A2 2 0 0 1 4 20V6A2 2 0 0 1 6 4H8",
            ],
            IconArt.Empty),
        ["pencil.line"] = new(
            [
                "M13 21H21", "M15 5L19 9",
                "M21.17 6.81A1 1 0 0 0 17.19 2.83L3.84 16.17A2 2 0 0 0 3.34 17L2.02 21.36A0.5 0.5 0 0 0 2.64 21.98L7 20.66A2 2 0 0 0 7.83 20.16Z",
            ],
            IconArt.Empty),
        ["laptopcomputer"] = new(
            [
                "M18 5A2 2 0 0 1 20 7V15.53A2 2 0 0 0 20.21 16.42L21.28 18.55A1 1 0 0 1 20.38 20H3.62A1 1 0 0 1 2.72 18.55L3.79 16.42A2 2 0 0 0 4 15.53V7A2 2 0 0 1 6 5Z",
                "M20.05 15.99H3.95",
            ],
            IconArt.Empty),
        ["keyboard"] = new(
            [
                "M10 8H10.01", "M12 12H12.01", "M14 8H14.01", "M16 12H16.01", "M18 8H18.01", "M6 8H6.01",
                "M7 16H17", "M8 12H8.01",
                "M4 4H20A2 2 0 0 1 22 6V18A2 2 0 0 1 20 20H4A2 2 0 0 1 2 18V6A2 2 0 0 1 4 4Z",
            ],
            IconArt.Empty),
    };

    /// <summary>
    /// Looks up an icon by symbol name (resolving aliases). Returns null if unknown.
    /// </summary>
    public static IconArt? Find(string? name)
    {
        if (string.IsNullOrEmpty(name))
        {
            return null;
        }

        string canonical = Same.TryGetValue(name, out string? mapped) ? mapped : name;
        if (Own.TryGetValue(canonical, out IconArt? own))
        {
            return own;
        }

        return Lucide.TryGetValue(canonical, out IconArt? lucide) ? lucide : null;
    }

    public static bool IsMirrored(string? name)
    {
        if (string.IsNullOrEmpty(name))
        {
            return false;
        }

        string canonical = Same.TryGetValue(name, out string? mapped) ? mapped : name;
        return Mirrored.Contains(canonical);
    }

    public static IEnumerable<string> AllNames()
    {
        foreach (string key in Own.Keys)
        {
            yield return key;
        }

        foreach (string key in Lucide.Keys)
        {
            yield return key;
        }
    }

    /// <summary>
    /// Converts IconPath's `o cx cy r` shorthand to standard SVG two-arc path syntax.
    /// Standard SVG path commands are returned unchanged.
    /// </summary>
    public static string ToSvgPath(string drawing)
    {
        if (string.IsNullOrWhiteSpace(drawing))
        {
            return string.Empty;
        }

        var span = drawing.AsSpan().Trim();
        if (span.Length > 0 && span[0] == 'o')
        {
            var reader = new PathReader(drawing);
            if (reader.TryReadCircle(out double cx, out double cy, out double r))
            {
                return string.Create(
                    CultureInfo.InvariantCulture,
                    $"M{cx - r:0.###} {cy:0.###}A{r:0.###} {r:0.###} 0 1 0 {cx + r:0.###} {cy:0.###}A{r:0.###} {r:0.###} 0 1 0 {cx - r:0.###} {cy:0.###}Z");
            }
        }

        return drawing;
    }

    /// <summary>
    /// Parses a drawing string (SVG absolute commands M, L, H, V, Q, C, A, Z or `o cx cy r`)
    /// directly into a WinUI PathGeometry scaled by `scale` (e.g. size / 24.0), and returns the
    /// estimated total path length in scaled units for stroke-trace animations.
    /// </summary>
    public static PathGeometry BuildGeometry(string drawing, double scale, out double estimatedLength)
    {
        var reader = new PathReader(drawing);
        return reader.BuildGeometry(scale, out estimatedLength);
    }

    public static PathGeometry BuildGeometry(string drawing, double scale = 1.0) =>
        BuildGeometry(drawing, scale, out _);

    private ref struct PathReader
    {
        private readonly string _text;
        private int _pos;

        public PathReader(string text)
        {
            _text = text;
            _pos = 0;
        }

        public bool TryReadCircle(out double cx, out double cy, out double r)
        {
            cx = cy = r = 0;
            SkipSpace();
            if (_pos >= _text.Length || _text[_pos] != 'o')
            {
                return false;
            }

            _pos++;
            return TryNumber(out cx) && TryNumber(out cy) && TryNumber(out r);
        }

        public PathGeometry BuildGeometry(double scale, out double totalLength)
        {
            var geometry = new PathGeometry { FillRule = FillRule.Nonzero };
            totalLength = 0;

            PathFigure? currentFigure = null;
            Point current = new(0, 0);
            Point figureStart = new(0, 0);
            char command = '\0';

            SkipSpace();
            while (_pos < _text.Length)
            {
                if (IsLetter(_text[_pos]))
                {
                    command = _text[_pos++];
                }
                else if (command == 'M')
                {
                    command = 'L';
                }

                switch (command)
                {
                    case 'M':
                        if (!TryPair(out double mx, out double my))
                        {
                            return geometry;
                        }

                        current = new Point(mx * scale, my * scale);
                        figureStart = current;
                        currentFigure = new PathFigure
                        {
                            StartPoint = current,
                            IsClosed = false,
                            IsFilled = true,
                        };
                        geometry.Figures.Add(currentFigure);
                        break;

                    case 'L':
                        if (!TryPair(out double lx, out double ly) || currentFigure is null)
                        {
                            return geometry;
                        }

                        Point lEnd = new(lx * scale, ly * scale);
                        totalLength += Dist(current, lEnd);
                        currentFigure.Segments.Add(new LineSegment { Point = lEnd });
                        current = lEnd;
                        break;

                    case 'H':
                        if (!TryNumber(out double hx) || currentFigure is null)
                        {
                            return geometry;
                        }

                        Point hEnd = new(hx * scale, current.Y);
                        totalLength += Math.Abs(hEnd.X - current.X);
                        currentFigure.Segments.Add(new LineSegment { Point = hEnd });
                        current = hEnd;
                        break;

                    case 'V':
                        if (!TryNumber(out double vy) || currentFigure is null)
                        {
                            return geometry;
                        }

                        Point vEnd = new(current.X, vy * scale);
                        totalLength += Math.Abs(vEnd.Y - current.Y);
                        currentFigure.Segments.Add(new LineSegment { Point = vEnd });
                        current = vEnd;
                        break;

                    case 'Q':
                        if (!TryPair(out double qcx, out double qcy) ||
                            !TryPair(out double qx, out double qy) ||
                            currentFigure is null)
                        {
                            return geometry;
                        }

                        Point qCtrl = new(qcx * scale, qcy * scale);
                        Point qEnd = new(qx * scale, qy * scale);
                        totalLength += 0.5 * (Dist(current, qEnd) + Dist(current, qCtrl) + Dist(qCtrl, qEnd));
                        currentFigure.Segments.Add(new QuadraticBezierSegment
                        {
                            Point1 = qCtrl,
                            Point2 = qEnd,
                        });
                        current = qEnd;
                        break;

                    case 'C':
                        if (!TryPair(out double c1x, out double c1y) ||
                            !TryPair(out double c2x, out double c2y) ||
                            !TryPair(out double cx, out double cy) ||
                            currentFigure is null)
                        {
                            return geometry;
                        }

                        Point c1 = new(c1x * scale, c1y * scale);
                        Point c2 = new(c2x * scale, c2y * scale);
                        Point cEnd = new(cx * scale, cy * scale);
                        totalLength += 0.5 * (Dist(current, cEnd) + Dist(current, c1) + Dist(c1, c2) + Dist(c2, cEnd));
                        currentFigure.Segments.Add(new BezierSegment
                        {
                            Point1 = c1,
                            Point2 = c2,
                            Point3 = cEnd,
                        });
                        current = cEnd;
                        break;

                    case 'A':
                        if (!TryNumber(out double rx) ||
                            !TryNumber(out double ry) ||
                            !TryNumber(out double rotation) ||
                            !TryNumber(out double isLarge) ||
                            !TryNumber(out double isForward) ||
                            !TryPair(out double ax, out double ay) ||
                            currentFigure is null)
                        {
                            return geometry;
                        }

                        Point aEnd = new(ax * scale, ay * scale);
                        double scaledRx = Math.Abs(rx) * scale;
                        double scaledRy = Math.Abs(ry) * scale;
                        double chord = Dist(current, aEnd);
                        double rAvg = Math.Max((scaledRx + scaledRy) * 0.5, chord * 0.5);
                        if (rAvg > 0 && chord > 0)
                        {
                            double sinHalf = Math.Clamp(chord / (2.0 * rAvg), 0.0, 1.0);
                            double angle = 2.0 * Math.Asin(sinHalf);
                            if (isLarge != 0)
                            {
                                angle = 2.0 * Math.PI - angle;
                            }

                            totalLength += rAvg * angle;
                        }

                        currentFigure.Segments.Add(new ArcSegment
                        {
                            Point = aEnd,
                            Size = new Size(scaledRx, scaledRy),
                            RotationAngle = rotation,
                            IsLargeArc = isLarge != 0,
                            SweepDirection = isForward != 0 ? SweepDirection.Clockwise : SweepDirection.Counterclockwise,
                        });
                        current = aEnd;
                        break;

                    case 'Z':
                        if (currentFigure is not null)
                        {
                            totalLength += Dist(current, figureStart);
                            currentFigure.IsClosed = true;
                            current = figureStart;
                        }

                        break;

                    case 'o':
                        if (!TryPair(out double ocx, out double ocy) || !TryNumber(out double or))
                        {
                            return geometry;
                        }

                        double scx = ocx * scale;
                        double scy = ocy * scale;
                        double sr = or * scale;
                        Point left = new(scx - sr, scy);
                        Point right = new(scx + sr, scy);
                        var circle = new PathFigure
                        {
                            StartPoint = left,
                            IsClosed = true,
                            IsFilled = true,
                        };
                        circle.Segments.Add(new ArcSegment
                        {
                            Point = right,
                            Size = new Size(sr, sr),
                            IsLargeArc = true,
                            SweepDirection = SweepDirection.Clockwise,
                        });
                        circle.Segments.Add(new ArcSegment
                        {
                            Point = left,
                            Size = new Size(sr, sr),
                            IsLargeArc = true,
                            SweepDirection = SweepDirection.Clockwise,
                        });
                        geometry.Figures.Add(circle);
                        currentFigure = circle;
                        current = left;
                        figureStart = left;
                        totalLength += 2.0 * Math.PI * sr;
                        break;

                    default:
                        return geometry;
                }

                SkipSpace();
            }

            return geometry;
        }

        private bool TryPair(out double x, out double y)
        {
            x = y = 0;
            return TryNumber(out x) && TryNumber(out y);
        }

        private bool TryNumber(out double value)
        {
            value = 0;
            SkipSpace();
            int start = _pos;
            if (_pos < _text.Length && (_text[_pos] == '-' || _text[_pos] == '+'))
            {
                _pos++;
            }

            bool hasPoint = false;
            while (_pos < _text.Length)
            {
                char ch = _text[_pos];
                if (ch == '.' && !hasPoint)
                {
                    hasPoint = true;
                }
                else if (ch < '0' || ch > '9')
                {
                    break;
                }

                _pos++;
            }

            if (_pos == start)
            {
                return false;
            }

            return double.TryParse(
                _text.AsSpan(start, _pos - start),
                NumberStyles.Float,
                CultureInfo.InvariantCulture,
                out value);
        }

        private void SkipSpace()
        {
            while (_pos < _text.Length && (_text[_pos] == ' ' || _text[_pos] == ',' || _text[_pos] == '\t' || _text[_pos] == '\n' || _text[_pos] == '\r'))
            {
                _pos++;
            }
        }

        private static bool IsLetter(char c) => (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');

        private static double Dist(Point a, Point b) => double.Hypot(b.X - a.X, b.Y - a.Y);
    }
}
