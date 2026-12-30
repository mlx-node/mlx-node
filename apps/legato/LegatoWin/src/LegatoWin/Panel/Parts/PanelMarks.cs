#nullable enable

using System;
using System.Globalization;
using System.Text;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoCore.Text;
using LegatoDesk;
using LegatoWin.AppState;
using LegatoWin.Design;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Automation.Peers;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Windows.UI;

namespace LegatoWin.Panel;

/// <summary>Tone mapping and common UI utilities for panel components.</summary>
internal static class PanelUi
{
    public const double Edge = 18.0;

    public static ArcTone ToArcTone(this Tone tone) => tone switch
    {
        Tone.Info => ArcTone.Info,
        Tone.Success => ArcTone.Success,
        Tone.Warning => ArcTone.Warning,
        Tone.Danger => ArcTone.Danger,
        Tone.Violet => ArcTone.Violet,
        _ => ArcTone.Neutral,
    };

    public static string MarkSymbol(this Tone tone) => tone switch
    {
        Tone.Success => "checkmark.circle",
        Tone.Danger => "exclamationmark.triangle",
        _ => "info.circle",
    };

    public static void ApplyStyle(Button button, string resourceKey)
    {
        if (Application.Current?.Resources.TryGetValue(resourceKey, out object? obj) == true &&
            obj is Style style)
        {
            button.Style = style;
        }
    }

    public static Button CreateSecondaryButton(string text, Action onClick, double radius = 12)
    {
        var btn = new Button
        {
            Content = text,
            UseSystemFocusVisuals = false,
            CornerRadius = new CornerRadius(radius),
        };
        ApplyStyle(btn, "ArcSecondaryButtonStyle");
        btn.CornerRadius = new CornerRadius(radius);
        ArcFocusRing.SetRadius(btn, radius);
        btn.Click += (_, _) => onClick();
        return btn;
    }

    public static Button CreatePrimaryButton(string text, Action onClick, double radius = 12)
    {
        var btn = new Button
        {
            Content = text,
            UseSystemFocusVisuals = false,
            CornerRadius = new CornerRadius(radius),
        };
        ApplyStyle(btn, "ArcPrimaryButtonStyle");
        btn.CornerRadius = new CornerRadius(radius);
        ArcFocusRing.SetRadius(btn, radius);
        btn.Click += (_, _) => onClick();
        return btn;
    }

    /// <summary>Collapses line breaks and repeated whitespace into single spaces for one-line previews.</summary>
    public static string WordsLine(string text)
    {
        if (string.IsNullOrEmpty(text)) return string.Empty;
        var sb = new StringBuilder(text.Length);
        bool lastWasSpace = true;
        foreach (char ch in text)
        {
            if (char.IsWhiteSpace(ch))
            {
                if (!lastWasSpace)
                {
                    sb.Append(' ');
                    lastWasSpace = true;
                }
            }
            else
            {
                sb.Append(ch);
                lastWasSpace = false;
            }
        }

        if (sb.Length > 0 && sb[^1] == ' ')
        {
            sb.Length--;
        }
        return sb.ToString();
    }

    public static string FormatCount(int count) => count.ToString("N0", CultureInfo.CurrentCulture);

    public static string FormatTooltip(string label, string? keys, bool hasKeys) =>
        hasKeys && !string.IsNullOrEmpty(keys) ? $"{label} ({keys})" : label;

    public static void Announce(UIElement element, string message, string activityId)
    {
        if (FrameworkElementAutomationPeer.FromElement(element) is { } peer)
        {
            peer.RaiseNotificationEvent(
                AutomationNotificationKind.ActionCompleted,
                AutomationNotificationProcessing.MostRecent,
                message,
                activityId);
        }
    }
}

/// <summary>1px horizontal separator in Arc RaisedLine color.</summary>
public sealed class Hairline : UserControl
{
    private readonly Border _line;

    public Hairline()
    {
        _line = new Border
        {
            Height = 1,
            HorizontalAlignment = HorizontalAlignment.Stretch
        };
        Height = 1;
        HorizontalAlignment = HorizontalAlignment.Stretch;
        IsHitTestVisible = false;
        Content = _line;
        AutomationProperties.SetAccessibilityView(this, AccessibilityView.Raw);
        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    private void ApplyTheme()
    {
        _line.Background = ArcTheme.RaisedLineBrush(ActualTheme);
    }
}

/// <summary>Panel content block with standard 18px horizontal and 14px vertical padding.</summary>
public sealed class PanelPart : UserControl
{
    private readonly Border _host;

    public UIElement? Child
    {
        get => _host.Child;
        set => _host.Child = value;
    }

    public PanelPart(UIElement child)
    {
        _host = new Border
        {
            Padding = new Thickness(PanelUi.Edge, 14, PanelUi.Edge, 14),
            HorizontalAlignment = HorizontalAlignment.Stretch,
            Child = child
        };
        HorizontalAlignment = HorizontalAlignment.Stretch;
        Content = _host;
    }
}

/// <summary>30x30 icon button inside a <see cref="GlideArea"/> with optional shortcut tooltip and overlay.</summary>
public sealed class PanelIconButton : UserControl
{
    private readonly Button _button;
    private readonly Grid _iconHost;
    private readonly LegatoIcon _icon;
    private readonly ContentPresenter _overlayPresenter;

    private string _label;
    private string? _keys;
    private bool _hasKeys;
    private Brush? _customTint;

    public Button InnerButton => _button;
    public LegatoIcon Icon => _icon;

    public string Symbol
    {
        get => _icon.Symbol;
        set
        {
            if (_icon.Symbol == value) return;
            _icon.Symbol = value;
            if (IsLoaded) _icon.DrawIn();
        }
    }

    public Brush? Tint
    {
        get => _customTint;
        set
        {
            _customTint = value;
            ApplyTint();
        }
    }

    public UIElement? OverlayContent
    {
        get => _overlayPresenter.Content as UIElement;
        set => _overlayPresenter.Content = value;
    }

    public bool IsButtonEnabled
    {
        get => _button.IsEnabled;
        set
        {
            _button.IsEnabled = value;
            Opacity = value ? 1.0 : 0.4;
        }
    }

    public PanelIconButton(
        string label,
        string symbol,
        Action onClick,
        string? keys = null,
        bool hasKeys = false,
        double radius = 10)
    {
        _label = label;
        _keys = keys;
        _hasKeys = hasKeys;

        _icon = new LegatoIcon(symbol, 16)
        {
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
        };

        _overlayPresenter = new ContentPresenter
        {
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
            IsHitTestVisible = false,
        };

        _iconHost = new Grid
        {
            Width = 30,
            Height = 30,
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
        };
        _iconHost.Children.Add(_icon);
        _iconHost.Children.Add(_overlayPresenter);

        _button = new Button
        {
            Content = _iconHost,
            Width = 30,
            Height = 30,
            MinWidth = 30,
            MinHeight = 30,
            Padding = new Thickness(0),
            CornerRadius = new CornerRadius(radius),
            HorizontalContentAlignment = HorizontalAlignment.Center,
            VerticalContentAlignment = VerticalAlignment.Center,
            UseSystemFocusVisuals = false,
        };
        PanelUi.ApplyStyle(_button, "ArcQuietButtonStyle");
        _button.Width = 30;
        _button.Height = 30;
        _button.MinWidth = 30;
        _button.MinHeight = 30;
        _button.Padding = new Thickness(0);
        _button.CornerRadius = new CornerRadius(radius);

        ArcFocusRing.SetRadius(_button, radius);
        GlideArea.SetTrack(_button, true);
        _button.Click += (_, _) => onClick();

        Content = _button;
        IsTabStop = false;
        ActualThemeChanged += (_, _) => ApplyTint();

        ApplyTint();
        UpdateLabels();
    }

    public void UpdateMeta(string label, string? keys, bool hasKeys)
    {
        _label = label;
        _keys = keys;
        _hasKeys = hasKeys;
        UpdateLabels();
    }

    private void ApplyTint()
    {
        _icon.Foreground = _customTint ?? ArcTheme.SecondaryBrush(ActualTheme);
    }

    private void UpdateLabels()
    {
        AutomationProperties.SetName(_button, _label);
        ToolTipService.SetToolTip(_button, PanelUi.FormatTooltip(_label, _keys, _hasKeys));
    }
}

/// <summary>Copy icon button that morphs into a green checkmark while <see cref="PanelModel.CopiedId"/> matches.</summary>
public sealed class CopyIconButton : UserControl
{
    private readonly PanelModel _model;
    private readonly string _id;
    private readonly PanelIconButton _iconButton;
    private string _text;
    private bool _hasKeys;

    public CopyIconButton(PanelModel model, string text, string id, bool hasKeys = false)
    {
        _model = model;
        _text = text;
        _id = id;
        _hasKeys = hasKeys;

        _iconButton = new PanelIconButton(
            label: "Copy",
            symbol: "square.on.square",
            onClick: () => _model.Copy(_text, _id),
            keys: id == PanelAnswer.MainId ? "Ctrl+C" : null,
            hasKeys: hasKeys);

        Content = _iconButton;
        IsTabStop = false;
        ActualThemeChanged += (_, _) => Refresh();
        Refresh();
    }

    public void Update(string text, bool isEnabled, bool hasKeys)
    {
        _text = text;
        _hasKeys = hasKeys;
        _iconButton.IsButtonEnabled = isEnabled;
        Refresh();
    }

    public void Refresh()
    {
        bool isCopied = _model.CopiedId == _id;
        _iconButton.Symbol = isCopied ? "checkmark" : "square.on.square";
        _iconButton.Tint = isCopied
            ? ArcTheme.SuccessBrush(ActualTheme)
            : ArcTheme.SecondaryBrush(ActualTheme);
        _iconButton.UpdateMeta(
            isCopied ? "Copied" : "Copy",
            _id == PanelAnswer.MainId ? "Ctrl+C" : null,
            _hasKeys);
    }
}

/// <summary>Read-aloud / stop button with loading spinner while Gemini TTS buffers.</summary>
public sealed class SpeakIconButton : UserControl
{
    private readonly PanelModel _model;
    private readonly string _id;
    private readonly PanelIconButton _iconButton;
    private readonly ProgressRing _spinner;

    public SpeakIconButton(PanelModel model, string id, Action speakAction)
    {
        _model = model;
        _id = id;

        _spinner = new ProgressRing
        {
            Width = 14,
            Height = 14,
            IsActive = false,
            Visibility = Visibility.Collapsed,
        };

        _iconButton = new PanelIconButton(
            label: "Read aloud",
            symbol: "speaker.wave.2",
            onClick: speakAction)
        {
            OverlayContent = _spinner,
        };

        Content = _iconButton;
        IsTabStop = false;
        ActualThemeChanged += (_, _) => Refresh();
        Refresh();
    }

    public void Refresh()
    {
        bool isOn = _model.Voice.SpeakingId == _id;
        bool waits = isOn && _model.Voice.State == VoiceState.Loading;

        _spinner.IsActive = waits;
        _spinner.Visibility = waits ? Visibility.Visible : Visibility.Collapsed;

        _iconButton.Symbol = isOn ? "stop.fill" : "speaker.wave.2";
        _iconButton.Tint = waits
            ? new SolidColorBrush(Color.FromArgb(0, 0, 0, 0))
            : isOn
                ? ArcTheme.ForegroundBrush(ActualTheme)
                : ArcTheme.SecondaryBrush(ActualTheme);
        _iconButton.UpdateMeta(isOn ? "Stop reading" : "Read aloud", null, false);
    }
}

/// <summary>Right-aligned attribution line showing model name &amp; local/cloud icon.</summary>
public sealed class SourceLine : UserControl
{
    private readonly LegatoIcon _icon;
    private readonly TextBlock _text;
    private AnswerSource? _source;
    private bool _isSent = true;

    public SourceLine()
    {
        _icon = new LegatoIcon("desktopcomputer", 14)
        {
            VerticalAlignment = VerticalAlignment.Center,
            Margin = new Thickness(0, 1, 0, 0),
        };

        _text = new TextBlock
        {
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Caption),
            TextWrapping = TextWrapping.Wrap,
            TextAlignment = TextAlignment.Right,
            VerticalAlignment = VerticalAlignment.Center,
        };

        var grid = new Grid { ColumnSpacing = 6, VerticalAlignment = VerticalAlignment.Center };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        Grid.SetColumn(_icon, 0);
        Grid.SetColumn(_text, 1);
        grid.Children.Add(_icon);
        grid.Children.Add(_text);

        Content = grid;
        IsTabStop = false;
        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    public void Update(AnswerSource? source, bool isSent = true)
    {
        _source = source;
        _isSent = isSent;

        if (source is null)
        {
            Visibility = Visibility.Collapsed;
            return;
        }

        Visibility = Visibility.Visible;
        _icon.Symbol = source.Symbol();
        string words = source.Words();
        _text.Text = words;

        string sentence = source.Sentence();
        ToolTipService.SetToolTip(this, isSent ? sentence : null);
        AutomationProperties.SetName(this, isSent ? $"{words}. {sentence}." : words);
    }

    private void ApplyTheme()
    {
        SolidColorBrush tertiary = ArcTheme.TertiaryBrush(ActualTheme);
        _icon.Foreground = tertiary;
        _text.Foreground = tertiary;
    }
}

/// <summary>Single helpful sentence with a leading tone icon.</summary>
public sealed class HintLine : UserControl
{
    private readonly LegatoIcon _icon;
    private readonly TextBlock _textBlock;
    private Tone _tone;

    public HintLine(string text, Tone tone = Tone.Warning)
    {
        _tone = tone;

        _icon = new LegatoIcon(tone.MarkSymbol(), 15)
        {
            VerticalAlignment = VerticalAlignment.Top,
            Margin = new Thickness(0, 1, 0, 0),
        };

        _textBlock = new TextBlock
        {
            Text = text,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            TextWrapping = TextWrapping.Wrap,
            VerticalAlignment = VerticalAlignment.Top,
        };

        var grid = new Grid { ColumnSpacing = 8 };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        Grid.SetColumn(_icon, 0);
        Grid.SetColumn(_textBlock, 1);
        grid.Children.Add(_icon);
        grid.Children.Add(_textBlock);

        Content = grid;
        IsTabStop = false;
        AutomationProperties.SetName(this, text);
        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    public void Update(string text, Tone tone = Tone.Warning)
    {
        _tone = tone;
        _icon.Symbol = tone.MarkSymbol();
        _textBlock.Text = text;
        AutomationProperties.SetName(this, text);
        ApplyTheme();
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _icon.Foreground = _tone.ToArcTone().ColorBrush(theme);
        _textBlock.Foreground = ArcTheme.ForegroundBrush(theme);
    }
}

/// <summary>Correction kind badge dot + explanation sentence for <see cref="CheckBox"/> rows.</summary>
public sealed class SuggestionReason : UserControl
{
    private readonly StatusDot _dot;
    private readonly TextBlock _kindText;
    private readonly TextBlock _reasonText;
    private readonly CorrectionKind _kind;

    public SuggestionReason(CorrectionKind kind, string reason)
    {
        _kind = kind;
        ArcTone arcTone = kind.ToneOf().ToArcTone();

        _dot = new StatusDot
        {
            Tone = arcTone,
            Size = 7,
            VerticalAlignment = VerticalAlignment.Top,
            Margin = new Thickness(0, 5, 0, 0),
        };

        _kindText = new TextBlock
        {
            Text = kind.DisplayName(),
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            VerticalAlignment = VerticalAlignment.Top,
        };

        _reasonText = new TextBlock
        {
            Text = reason,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            TextWrapping = TextWrapping.Wrap,
            VerticalAlignment = VerticalAlignment.Top,
        };

        var stack = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 2,
        };
        if (!string.IsNullOrWhiteSpace(reason))
        {
            stack.Children.Add(_reasonText);
        }
        else
        {
            stack.Children.Add(_kindText);
        }

        var grid = new Grid { ColumnSpacing = 8 };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        Grid.SetColumn(_dot, 0);
        Grid.SetColumn(stack, 1);
        grid.Children.Add(_dot);
        grid.Children.Add(stack);

        Content = grid;
        IsTabStop = false;
        AutomationProperties.SetName(this, string.IsNullOrWhiteSpace(reason) ? kind.DisplayName() : $"{kind.DisplayName()}: {reason}");
        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _kindText.Foreground = _kind.ToneOf().ToArcTone().InkBrush(theme);
        _reasonText.Foreground = ArcTheme.SecondaryBrush(theme);
    }
}

/// <summary>Inline voice error or Gemini consent card shown under the spoken text.</summary>
public sealed class VoiceHint : UserControl
{
    private const string SystemVoiceLabel = "Use the Windows voice";

    private readonly DeskModel _app;
    private readonly PanelModel _model;
    private readonly string _id;
    private readonly ContentPresenter _host;

    private VoiceProblem? _lastProblem;

    public VoiceHint(DeskModel app, PanelModel model, string id)
    {
        _app = app;
        _model = model;
        _id = id;
        _host = new ContentPresenter { HorizontalAlignment = HorizontalAlignment.Stretch };

        Content = _host;
        IsTabStop = false;
        Refresh();
    }

    public void Refresh()
    {
        VoiceProblem? problem = _model.ProblemOfVoice(_id);
        if (Equals(problem, _lastProblem) && _host.Content is not null)
        {
            Visibility = problem is not null ? Visibility.Visible : Visibility.Collapsed;
            return;
        }

        _lastProblem = problem;
        if (problem is null)
        {
            _host.Content = null;
            Visibility = Visibility.Collapsed;
            return;
        }

        Visibility = Visibility.Visible;

        if (problem.Kind == VoiceProblemKind.Model &&
            problem.WritingProblem is { Kind: WritingProblemKind.NeedsConsent, Provider: { } provider })
        {
            _host.Content = new ConsentCard(
                _app,
                provider,
                onAllowed: _model.SpeakAgain,
                declineTitle: SystemVoiceLabel,
                onDecline: _model.SpeakWithSystem);
            return;
        }

        var stack = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 8,
        };
        stack.Children.Add(new HintLine(FormatProblemWords(problem), Tone.Warning));

        var buttons = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
        };

        if (problem.Kind == VoiceProblemKind.Model)
        {
            if (problem.WritingProblem?.Kind == WritingProblemKind.NotSetUp)
            {
                buttons.Children.Add(PanelUi.CreateSecondaryButton("Add a key", () => _app.ShowSettings(SettingsPage.Model)));
            }
            buttons.Children.Add(PanelUi.CreateSecondaryButton(SystemVoiceLabel, _model.SpeakWithSystem));
        }
        else if (problem.Kind == VoiceProblemKind.NoVoice)
        {
            buttons.Children.Add(PanelUi.CreateSecondaryButton("Voice settings", () => _app.ShowSettings(SettingsPage.Voice)));
        }

        stack.Children.Add(buttons);
        _host.Content = stack;
    }

    private static string FormatProblemWords(VoiceProblem problem) => problem.Kind switch
    {
        VoiceProblemKind.Model when problem.WritingProblem?.Kind == WritingProblemKind.NotSetUp =>
            "The natural voice needs a Gemini key.",
        VoiceProblemKind.Model when problem.WritingProblem is { } reason =>
            $"{reason.Title()}. {reason.Advice()}",
        VoiceProblemKind.NoVoice when !string.IsNullOrEmpty(problem.LanguageTag) =>
            $"This PC has no voice for {Languages.EnglishName(problem.LanguageTag)}. Download one in Windows Settings, under Time & language, Speech.",
        _ => "Could not read this text aloud.",
    };
}
