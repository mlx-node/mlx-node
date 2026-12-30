#nullable enable

using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Media;
using Windows.UI;
using Windows.UI.Text;

namespace LegatoWin.Design;

/// <summary>
/// Semantic state tones from Arc / Portato. On its Fill, text takes Ink and a mark takes Color.
/// </summary>
public enum ArcTone
{
    Neutral,
    Success,
    Warning,
    Danger,
    Info,
    Violet,
}

/// <summary>
/// Desktop typography scale from Type.swift (macOS / Windows desk reading sizes).
/// </summary>
public enum ArcTextStyle
{
    LargeTitle,
    Title,
    Title2,
    Title3,
    Headline,
    Body,
    Callout,
    Subheadline,
    Footnote,
    Caption,
    Caption2,
}

public enum ArcFontFace
{
    Regular,
    Medium,
    Bold,
}

/// <summary>
/// Bundled Inter (UI), Geist (Display), and Geist Mono (Code) font helpers with graceful Windows 11 fallbacks.
/// </summary>
public static class ArcFonts
{
    private const string UiFallback = ", Segoe UI Variable, Segoe UI";
    private const string CodeFallback = ", Cascadia Mono, Consolas";

    public static FontFamily UiRegular { get; } = new("ms-appx:///Assets/Fonts/Inter-Regular.ttf#Inter" + UiFallback);
    public static FontFamily UiMedium { get; } = new("ms-appx:///Assets/Fonts/Inter-Medium.ttf#Inter" + UiFallback);
    public static FontFamily UiBold { get; } = new("ms-appx:///Assets/Fonts/Inter-Bold.ttf#Inter" + UiFallback);
    public static FontFamily UiItalic { get; } = new("ms-appx:///Assets/Fonts/Inter-Italic.ttf#Inter" + UiFallback);
    public static FontFamily UiBoldItalic { get; } = new("ms-appx:///Assets/Fonts/Inter-BoldItalic.ttf#Inter" + UiFallback);

    public static FontFamily DisplayRegular { get; } = new("ms-appx:///Assets/Fonts/Geist-Regular.ttf#Geist" + UiFallback);
    public static FontFamily DisplayMedium { get; } = new("ms-appx:///Assets/Fonts/Geist-Medium.ttf#Geist" + UiFallback);

    public static FontFamily CodeRegular { get; } = new("ms-appx:///Assets/Fonts/GeistMono-Regular.ttf#Geist Mono" + CodeFallback);
    public static FontFamily CodeMedium { get; } = new("ms-appx:///Assets/Fonts/GeistMono-Medium.ttf#Geist Mono" + CodeFallback);

    public static FontFamily Ui(ArcFontFace face = ArcFontFace.Regular) => face switch
    {
        ArcFontFace.Medium => UiMedium,
        ArcFontFace.Bold => UiBold,
        _ => UiRegular,
    };

    public static FontFamily Display(ArcFontFace face = ArcFontFace.Medium) => face switch
    {
        ArcFontFace.Regular => DisplayRegular,
        _ => DisplayMedium,
    };

    public static FontFamily Code(ArcFontFace face = ArcFontFace.Regular) => face switch
    {
        ArcFontFace.Medium => CodeMedium,
        _ => CodeRegular,
    };

    public static FontWeight Weight(ArcFontFace face) => face switch
    {
        ArcFontFace.Medium => FontWeights.Medium,
        ArcFontFace.Bold => FontWeights.Bold,
        _ => FontWeights.Normal,
    };

    /// <summary>
    /// Exact desktop point sizes from Type.swift.
    /// </summary>
    public static double Size(ArcTextStyle style) => style switch
    {
        ArcTextStyle.LargeTitle => 26,
        ArcTextStyle.Title => 22,
        ArcTextStyle.Title2 => 18,
        ArcTextStyle.Title3 => 16,
        ArcTextStyle.Headline => 14,
        ArcTextStyle.Body => 14,
        ArcTextStyle.Callout => 13,
        ArcTextStyle.Subheadline => 13,
        ArcTextStyle.Footnote => 12,
        ArcTextStyle.Caption => 11,
        ArcTextStyle.Caption2 => 10,
        _ => 14,
    };

    /// <summary>
    /// Display tracking (-0.03em) in WinUI CharacterSpacing units (1/1000 em).
    /// </summary>
    public const int DisplayCharacterSpacing = -30;

    /// <summary>
    /// Body tracking (-0.01em) in WinUI CharacterSpacing units (1/1000 em).
    /// </summary>
    public const int BodyCharacterSpacing = -10;
}

/// <summary>
/// Exact Light and Dark semantic tokens from Portato Theme.swift and Arc foundation.css.
/// </summary>
public static class ArcTheme
{
    public const double CardRadius = 20;
    public const double PanelRadius = 14;
    public const double ControlRadius = 10;
    public const double WellRadius = 10;
    public const double Reach = 28;
    public const double BodyCap = 10;
    public const double ReadableWidth = 720;

    public static bool IsDark(ElementTheme theme) => theme switch
    {
        ElementTheme.Dark => true,
        ElementTheme.Light => false,
        _ => Application.Current is { RequestedTheme: ApplicationTheme.Dark },
    };

    public static bool IsDark(FrameworkElement? element) =>
        element is not null ? IsDark(element.ActualTheme) : IsDark(ElementTheme.Default);

    public static ElementTheme ResolveTheme(FrameworkElement? element) =>
        IsDark(element) ? ElementTheme.Dark : ElementTheme.Light;

    // Surfaces & Borders
    public static Color Background(ElementTheme theme = ElementTheme.Default) => Dynamic(0xFFFFFF, 0x141414, theme);
    public static Color Surface(ElementTheme theme = ElementTheme.Default) => Dynamic(0xFFFFFF, 0x191919, theme);
    public static Color Muted(ElementTheme theme = ElementTheme.Default) => Dynamic(0xF8F8F8, 0x242424, theme);
    public static Color Border(ElementTheme theme = ElementTheme.Default) => Dynamic(0xE9E9E9, 0x2B2B2B, theme);
    public static Color BorderSubtle(ElementTheme theme = ElementTheme.Default) => Dynamic(0xF3F3F3, 0x222222, theme);
    public static Color BorderStrong(ElementTheme theme = ElementTheme.Default) => Dynamic(0xC4C4C4, 0x484848, theme);

    // Raised floating surfaces
    public static Color Raised(ElementTheme theme = ElementTheme.Default) => Dynamic(0xFFFFFF, 0x1F1F1F, theme);
    public static Color RaisedBorder(ElementTheme theme = ElementTheme.Default) => Dynamic(0xE9E9E9, 0x2F2F2F, theme);
    public static Color RaisedLine(ElementTheme theme = ElementTheme.Default) => Dynamic(0xF3F3F3, 0x292929, theme);
    public static Color RaisedWell(ElementTheme theme = ElementTheme.Default) => Dynamic(0xF8F8F8, 0x262626, theme);

    // Text & Ink
    public static Color Foreground(ElementTheme theme = ElementTheme.Default) => Dynamic(0x0B0B0B, 0xF2F2F2, theme);
    public static Color Secondary(ElementTheme theme = ElementTheme.Default) => Dynamic(0x585858, 0xB4B4B4, theme);
    public static Color Tertiary(ElementTheme theme = ElementTheme.Default) => Dynamic(0x717171, 0x8C8C8C, theme);
    public static Color Accent(ElementTheme theme = ElementTheme.Default) => Dynamic(0x353535, 0xBDBEBE, theme);
    public static Color AccentStrong(ElementTheme theme = ElementTheme.Default) => Dynamic(0x1F1F1F, 0xE1E1E1, theme);

    // Controls
    public static Color ControlOn(ElementTheme theme = ElementTheme.Default) => Dynamic(0x1D1D1D, 0xE8E8E8, theme);
    public static Color ControlTrack(ElementTheme theme = ElementTheme.Default) => Dynamic(0xDCDCDC, 0x353535, theme);
    public static Color ControlThumb(ElementTheme theme = ElementTheme.Default) => Dynamic(0xFFFFFF, 0xF5F5F5, theme);
    public static Color ControlThumbOn(ElementTheme theme = ElementTheme.Default) => Dynamic(0xFFFFFF, 0x141414, theme);
    public static Color ControlFill(ElementTheme theme = ElementTheme.Default) => Dynamic(0x1D1D1D, 0x868686, theme);

    // Interaction states
    public static Color Picked(ElementTheme theme = ElementTheme.Default) => Dynamic(0x0B0B0B, 0xF2F2F2, 0.08, 0.08, theme);
    public static Color Hover(ElementTheme theme = ElementTheme.Default) => Dynamic(0x0B0B0B, 0xF2F2F2, 0.055, 0.075, theme);
    public static Color Pressed(ElementTheme theme = ElementTheme.Default) => Dynamic(0x0B0B0B, 0xF2F2F2, 0.10, 0.13, theme);
    public static Color Focus(ElementTheme theme = ElementTheme.Default) => Dynamic(0x1F1F1F, 0xE1E1E1, 0.72, 0.72, theme);

    // Semantic hues
    public static Color Success(ElementTheme theme = ElementTheme.Default) => Dynamic(0x00774E, 0x55D69F, theme);
    public static Color Warning(ElementTheme theme = ElementTheme.Default) => Dynamic(0x9F6202, 0xF2BD68, theme);
    public static Color Danger(ElementTheme theme = ElementTheme.Default) => Dynamic(0xBB2C54, 0xF0738F, theme);
    public static Color Info(ElementTheme theme = ElementTheme.Default) => Dynamic(0x136D9E, 0x7CC4F0, theme);
    public static Color Violet(ElementTheme theme = ElementTheme.Default) => Dynamic(0x6850B9, 0xAA9DF4, theme);

    // Code tokens
    public static Color CodeComment(ElementTheme theme = ElementTheme.Default) => Dynamic(0x6C6C6C, 0x929292, theme);
    public static Color CodeString(ElementTheme theme = ElementTheme.Default) => Dynamic(0x027650, 0x55D69F, theme);
    public static Color CodeNumber(ElementTheme theme = ElementTheme.Default) => Dynamic(0x985602, 0xF2BD68, theme);
    public static Color CodeType(ElementTheme theme = ElementTheme.Default) => Dynamic(0x007176, 0x52D0D4, theme);
    public static Color CodeRegexp(ElementTheme theme = ElementTheme.Default) => Dynamic(0x943FA2, 0xDD8FE9, theme);

    // Categorical series
    public static Color Series(int index, ElementTheme theme = ElementTheme.Default) => (index % 8) switch
    {
        0 => Dynamic(0x2A78D6, 0x3987E5, theme),
        1 => Dynamic(0xEB6834, 0xD95926, theme),
        2 => Dynamic(0x1BAF7A, 0x199E70, theme),
        3 => Dynamic(0xEDA100, 0xC98500, theme),
        4 => Dynamic(0xE87BA4, 0xD55181, theme),
        5 => Dynamic(0x008300, 0x008300, theme),
        6 => Dynamic(0x6250D6, 0x9085E9, theme),
        7 => Dynamic(0xE34948, 0xE66767, theme),
        _ => SeriesOther(theme),
    };

    public static Color SeriesOther(ElementTheme theme = ElementTheme.Default) => Dynamic(0x868686, 0x7A7A7A, theme);

    // Tone pairs (mark color, badge/tile fill, badge/tile text ink)
    public static Color ToneColor(ArcTone tone, ElementTheme theme = ElementTheme.Default) => tone switch
    {
        ArcTone.Neutral => Secondary(theme),
        ArcTone.Success => Success(theme),
        ArcTone.Warning => Warning(theme),
        ArcTone.Danger => Danger(theme),
        ArcTone.Info => Info(theme),
        ArcTone.Violet => Violet(theme),
        _ => Secondary(theme),
    };

    public static Color ToneFill(ArcTone tone, ElementTheme theme = ElementTheme.Default) => tone switch
    {
        ArcTone.Neutral => Dynamic(0xEDEDED, 0x292929, theme),
        ArcTone.Success => Dynamic(0xE8F1EC, 0x232D27, theme),
        ArcTone.Warning => Dynamic(0xF6EFE8, 0x2F2A23, theme),
        ArcTone.Danger => Dynamic(0xFBEBED, 0x302426, theme),
        ArcTone.Info => Dynamic(0xE8F0F6, 0x252B2F, theme),
        ArcTone.Violet => Dynamic(0xEEEDF9, 0x28272F, theme),
        _ => Muted(theme),
    };

    public static Color ToneInk(ArcTone tone, ElementTheme theme = ElementTheme.Default) => tone switch
    {
        ArcTone.Neutral => Dynamic(0x4A4A4A, 0xB8B8B8, theme),
        ArcTone.Success => Dynamic(0x006442, 0x62D8A4, theme),
        ArcTone.Warning => Dynamic(0x774B11, 0xF2C171, theme),
        ArcTone.Danger => Dynamic(0x9C2947, 0xF17C95, theme),
        ArcTone.Info => Dynamic(0x175C84, 0x84C7F0, theme),
        ArcTone.Violet => Dynamic(0x57449A, 0xAEA2F4, theme),
        _ => Foreground(theme),
    };

    // Brush helpers
    public static SolidColorBrush Brush(Color color) => new(color);

    public static SolidColorBrush BackgroundBrush(ElementTheme theme = ElementTheme.Default) => Brush(Background(theme));
    public static SolidColorBrush SurfaceBrush(ElementTheme theme = ElementTheme.Default) => Brush(Surface(theme));
    public static SolidColorBrush MutedBrush(ElementTheme theme = ElementTheme.Default) => Brush(Muted(theme));
    public static SolidColorBrush BorderBrush(ElementTheme theme = ElementTheme.Default) => Brush(Border(theme));
    public static SolidColorBrush BorderSubtleBrush(ElementTheme theme = ElementTheme.Default) => Brush(BorderSubtle(theme));
    public static SolidColorBrush BorderStrongBrush(ElementTheme theme = ElementTheme.Default) => Brush(BorderStrong(theme));
    public static SolidColorBrush RaisedBrush(ElementTheme theme = ElementTheme.Default) => Brush(Raised(theme));
    public static SolidColorBrush RaisedBorderBrush(ElementTheme theme = ElementTheme.Default) => Brush(RaisedBorder(theme));
    public static SolidColorBrush RaisedLineBrush(ElementTheme theme = ElementTheme.Default) => Brush(RaisedLine(theme));
    public static SolidColorBrush RaisedWellBrush(ElementTheme theme = ElementTheme.Default) => Brush(RaisedWell(theme));
    public static SolidColorBrush ForegroundBrush(ElementTheme theme = ElementTheme.Default) => Brush(Foreground(theme));
    public static SolidColorBrush SecondaryBrush(ElementTheme theme = ElementTheme.Default) => Brush(Secondary(theme));
    public static SolidColorBrush TertiaryBrush(ElementTheme theme = ElementTheme.Default) => Brush(Tertiary(theme));
    public static SolidColorBrush AccentBrush(ElementTheme theme = ElementTheme.Default) => Brush(Accent(theme));
    public static SolidColorBrush AccentStrongBrush(ElementTheme theme = ElementTheme.Default) => Brush(AccentStrong(theme));
    public static SolidColorBrush ControlOnBrush(ElementTheme theme = ElementTheme.Default) => Brush(ControlOn(theme));
    public static SolidColorBrush ControlTrackBrush(ElementTheme theme = ElementTheme.Default) => Brush(ControlTrack(theme));
    public static SolidColorBrush ControlThumbBrush(ElementTheme theme = ElementTheme.Default) => Brush(ControlThumb(theme));
    public static SolidColorBrush ControlThumbOnBrush(ElementTheme theme = ElementTheme.Default) => Brush(ControlThumbOn(theme));
    public static SolidColorBrush ControlFillBrush(ElementTheme theme = ElementTheme.Default) => Brush(ControlFill(theme));
    public static SolidColorBrush PickedBrush(ElementTheme theme = ElementTheme.Default) => Brush(Picked(theme));
    public static SolidColorBrush HoverBrush(ElementTheme theme = ElementTheme.Default) => Brush(Hover(theme));
    public static SolidColorBrush PressedBrush(ElementTheme theme = ElementTheme.Default) => Brush(Pressed(theme));
    public static SolidColorBrush FocusBrush(ElementTheme theme = ElementTheme.Default) => Brush(Focus(theme));
    public static SolidColorBrush SuccessBrush(ElementTheme theme = ElementTheme.Default) => Brush(Success(theme));
    public static SolidColorBrush WarningBrush(ElementTheme theme = ElementTheme.Default) => Brush(Warning(theme));
    public static SolidColorBrush DangerBrush(ElementTheme theme = ElementTheme.Default) => Brush(Danger(theme));
    public static SolidColorBrush InfoBrush(ElementTheme theme = ElementTheme.Default) => Brush(Info(theme));
    public static SolidColorBrush VioletBrush(ElementTheme theme = ElementTheme.Default) => Brush(Violet(theme));

    public static SolidColorBrush ToneColorBrush(ArcTone tone, ElementTheme theme = ElementTheme.Default) => Brush(ToneColor(tone, theme));
    public static SolidColorBrush ToneFillBrush(ArcTone tone, ElementTheme theme = ElementTheme.Default) => Brush(ToneFill(tone, theme));
    public static SolidColorBrush ToneInkBrush(ArcTone tone, ElementTheme theme = ElementTheme.Default) => Brush(ToneInk(tone, theme));

    public static Color Dynamic(uint lightRgb, uint darkRgb, ElementTheme theme = ElementTheme.Default) =>
        FromRgb(IsDark(theme) ? darkRgb : lightRgb, 255);

    public static Color Dynamic(
        uint lightRgb,
        uint darkRgb,
        double lightAlpha,
        double darkAlpha,
        ElementTheme theme = ElementTheme.Default)
    {
        bool dark = IsDark(theme);
        double alpha = dark ? darkAlpha : lightAlpha;
        byte a = (byte)System.Math.Clamp(System.Math.Round(alpha * 255.0), 0, 255);
        return FromRgb(dark ? darkRgb : lightRgb, a);
    }

    public static Color FromRgb(uint rgb, byte alpha = 255) =>
        Color.FromArgb(alpha, (byte)((rgb >> 16) & 0xFF), (byte)((rgb >> 8) & 0xFF), (byte)(rgb & 0xFF));
}

public static class ArcToneExtensions
{
    public static Color Color(this ArcTone tone, ElementTheme theme = ElementTheme.Default) => ArcTheme.ToneColor(tone, theme);
    public static Color Fill(this ArcTone tone, ElementTheme theme = ElementTheme.Default) => ArcTheme.ToneFill(tone, theme);
    public static Color Ink(this ArcTone tone, ElementTheme theme = ElementTheme.Default) => ArcTheme.ToneInk(tone, theme);

    public static SolidColorBrush ColorBrush(this ArcTone tone, ElementTheme theme = ElementTheme.Default) => ArcTheme.ToneColorBrush(tone, theme);
    public static SolidColorBrush FillBrush(this ArcTone tone, ElementTheme theme = ElementTheme.Default) => ArcTheme.ToneFillBrush(tone, theme);
    public static SolidColorBrush InkBrush(this ArcTone tone, ElementTheme theme = ElementTheme.Default) => ArcTheme.ToneInkBrush(tone, theme);
}
