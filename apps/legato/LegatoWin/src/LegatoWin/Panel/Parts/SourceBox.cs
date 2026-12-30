#nullable enable

using System;
using System.Globalization;
using LegatoCore.Model;
using LegatoDesk;
using LegatoWin.Design;
using Microsoft.UI.Input;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Windows.ApplicationModel.DataTransfer;
using Windows.Foundation;
using Windows.System;
using Windows.UI;
using Windows.UI.Core;

namespace LegatoWin.Panel;

/// <summary>
/// Source text region of the panel:
/// - Folded: single-line truncated preview with soft fade + Speak button. Clicking expands to edit.
/// - Expanded: RaisedWell rounded container (radius 12) with auto-growing TextBox (maxHeight 180),
///   Enter to start / Shift+Enter for newline, >20K char warning, bottom toolbar (Screen OCR / Speak /
///   Clear / Collapse) + circular arrow.up Start button.
/// Ported 1:1 from LegatoMac/Panel/Parts/SourceBox.swift &amp; SourceEditor.swift.
/// </summary>
public sealed class SourceBox : UserControl
{
    public const string Prompt = "Type or paste a text, or drop a picture";
    private const double MaxEditorHeight = 180.0;

    private readonly PanelModel _model;

    // Folded view
    private readonly Grid _foldedRoot;
    private readonly Button _foldedButton;
    private readonly TextBlock _foldedText;
    private readonly Border _foldedFade;
    private readonly GlideArea _foldedSpeakGlide;
    private readonly SpeakIconButton _foldedSpeak;

    // Expanded view
    private readonly Border _openCard;
    private readonly TextBox _editor;
    private readonly HintLine _tooLongHint;
    private readonly GlideArea _toolGlide;
    private readonly PanelIconButton _screenButton;
    private readonly SpeakIconButton _openSpeak;
    private readonly PanelIconButton _clearButton;
    private readonly PanelIconButton _collapseButton;
    private readonly Button _startButton;
    private readonly Border _startCircle;
    private readonly LegatoIcon _startIcon;

    private bool _syncingText;
    private bool _isComposing;

    public bool IsEditorFocused => _editor.FocusState != FocusState.Unfocused;
    public bool IsComposing => _isComposing;
    public bool HasEditorSelection => IsEditorFocused && _editor.SelectionLength > 0;
    public TextBox Editor => _editor;

    public SourceBox(PanelModel model)
    {
        _model = model;

        // ---------------------------------------------------------------------
        // Folded 1-line source
        // ---------------------------------------------------------------------
        _foldedText = new TextBlock
        {
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            MaxLines = 1,
            TextWrapping = TextWrapping.NoWrap,
            TextTrimming = TextTrimming.Clip,
            VerticalAlignment = VerticalAlignment.Center,
        };

        _foldedFade = new Border
        {
            Width = 36,
            HorizontalAlignment = HorizontalAlignment.Right,
            VerticalAlignment = VerticalAlignment.Stretch,
            IsHitTestVisible = false,
        };

        var foldedClipGrid = new Grid
        {
            MinHeight = 30,
            Padding = new Thickness(10, 0, 10, 0),
            HorizontalAlignment = HorizontalAlignment.Stretch,
        };
        foldedClipGrid.Children.Add(_foldedText);
        foldedClipGrid.Children.Add(_foldedFade);

        _foldedButton = new Button
        {
            Content = foldedClipGrid,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            HorizontalContentAlignment = HorizontalAlignment.Stretch,
            MinHeight = 30,
            Padding = new Thickness(0),
            CornerRadius = new CornerRadius(10),
            UseSystemFocusVisuals = false,
        };
        PanelUi.ApplyStyle(_foldedButton, "ArcPlainButtonStyle");
        _foldedButton.Padding = new Thickness(0);
        _foldedButton.MinHeight = 30;
        _foldedButton.HorizontalAlignment = HorizontalAlignment.Stretch;
        _foldedButton.HorizontalContentAlignment = HorizontalAlignment.Stretch;
        ArcFocusRing.SetRadius(_foldedButton, 10);
        ToolTipService.SetToolTip(_foldedButton, "Change the text");
        AutomationProperties.SetName(_foldedButton, "Your text");
        AutomationProperties.SetHelpText(_foldedButton, "Opens it to change it");
        _foldedButton.Click += (_, _) =>
        {
            _model.IsTextOpen = true;
            DispatcherQueue?.TryEnqueue(FocusEditor);
        };

        _foldedSpeak = new SpeakIconButton(_model, PanelModel.SourceId, _model.SpeakText);
        _foldedSpeakGlide = new GlideArea
        {
            Radius = 10,
            VerticalAlignment = VerticalAlignment.Center,
        };
        _foldedSpeakGlide.Children.Add(_foldedSpeak);

        _foldedRoot = new Grid { ColumnSpacing = 0 };
        _foldedRoot.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        _foldedRoot.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(_foldedButton, 0);
        Grid.SetColumn(_foldedSpeakGlide, 1);
        _foldedRoot.Children.Add(_foldedButton);
        _foldedRoot.Children.Add(_foldedSpeakGlide);

        // ---------------------------------------------------------------------
        // Expanded RaisedWell editor card
        // ---------------------------------------------------------------------
        var transparent = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
        _editor = new TextBox
        {
            PlaceholderText = Prompt,
            AcceptsReturn = true,
            TextWrapping = TextWrapping.Wrap,
            IsSpellCheckEnabled = false,
            IsTextPredictionEnabled = false,
            FontFamily = ArcFonts.UiRegular,
            FontSize = _model.TextSize,
            MaxHeight = MaxEditorHeight,
            BorderThickness = new Thickness(0),
            Background = transparent,
            Padding = new Thickness(10, 9, 10, 4),
            MinHeight = 32,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            UseSystemFocusVisuals = false,
        };
        _editor.Resources["TextControlBackgroundPointerOver"] = transparent;
        _editor.Resources["TextControlBackgroundFocused"] = transparent;
        _editor.Resources["TextControlBorderBrush"] = transparent;
        _editor.Resources["TextControlBorderBrushPointerOver"] = transparent;
        _editor.Resources["TextControlBorderBrushFocused"] = transparent;
        ScrollViewer.SetVerticalScrollBarVisibility(_editor, ScrollBarVisibility.Auto);
        AutomationProperties.SetName(_editor, "Text");

        _editor.TextChanged += OnEditorTextChanged;
        _editor.TextCompositionStarted += (_, _) => _isComposing = true;
        _editor.TextCompositionEnded += (_, _) =>
        {
            _isComposing = false;
            if (!_syncingText && _model.Text != _editor.Text)
            {
                _model.Text = _editor.Text;
            }
        };
        _editor.AddHandler(UIElement.PreviewKeyDownEvent, new KeyEventHandler(OnEditorPreviewKeyDown), true);
        _editor.Paste += OnEditorPaste;

        _tooLongHint = new HintLine(string.Empty, Tone.Warning)
        {
            Margin = new Thickness(10, 0, 10, 0),
            Visibility = Visibility.Collapsed,
        };

        _screenButton = new PanelIconButton("Text from the screen", "text.viewfinder", () => _model.OnReadScreen?.Invoke());
        _openSpeak = new SpeakIconButton(_model, PanelModel.SourceId, _model.SpeakText);
        _clearButton = new PanelIconButton("Empty the field", "xmark.circle", _model.ForgetText);
        _collapseButton = new PanelIconButton("Show one line", "chevron.up", () => _model.IsTextOpen = false);

        var toolsStack = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 0,
            VerticalAlignment = VerticalAlignment.Center,
        };
        toolsStack.Children.Add(_screenButton);
        toolsStack.Children.Add(_openSpeak);
        toolsStack.Children.Add(_clearButton);
        toolsStack.Children.Add(_collapseButton);

        _toolGlide = new GlideArea
        {
            Radius = 10,
            VerticalAlignment = VerticalAlignment.Center,
        };
        _toolGlide.Children.Add(toolsStack);

        _startIcon = new LegatoIcon("arrow.up", 15)
        {
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
        };
        _startCircle = new Border
        {
            Width = 24,
            Height = 24,
            CornerRadius = new CornerRadius(12),
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
            Child = _startIcon,
        };
        var startHitTarget = new Grid
        {
            Width = 30,
            Height = 30,
            Background = transparent,
            Children = { _startCircle },
        };

        _startButton = new Button
        {
            Content = startHitTarget,
            Width = 30,
            Height = 30,
            MinWidth = 30,
            MinHeight = 30,
            Padding = new Thickness(0),
            CornerRadius = new CornerRadius(15),
            UseSystemFocusVisuals = false,
        };
        PanelUi.ApplyStyle(_startButton, "ArcQuietButtonStyle");
        _startButton.Width = 30;
        _startButton.Height = 30;
        _startButton.MinWidth = 30;
        _startButton.MinHeight = 30;
        _startButton.Padding = new Thickness(0);
        _startButton.CornerRadius = new CornerRadius(15);
        ArcFocusRing.SetRadius(_startButton, 15);
        AutomationProperties.SetName(_startButton, "Start");
        ToolTipService.SetToolTip(_startButton, "Start (Enter)");
        _startButton.Click += (_, _) => _model.Start(isNew: !_model.IsChanged);

        var bottomBar = new Grid
        {
            Padding = new Thickness(2, 0, 4, 2),
        };
        bottomBar.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        bottomBar.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(_toolGlide, 0);
        Grid.SetColumn(_startButton, 1);
        bottomBar.Children.Add(_toolGlide);
        bottomBar.Children.Add(_startButton);

        var openStack = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 4,
        };
        openStack.Children.Add(_editor);
        openStack.Children.Add(_tooLongHint);
        openStack.Children.Add(bottomBar);

        _openCard = new Border
        {
            CornerRadius = new CornerRadius(12),
            Child = openStack,
        };

        var outer = new Grid
        {
            Padding = new Thickness(8, 0, 8, 6),
        };
        outer.Children.Add(_foldedRoot);
        outer.Children.Add(_openCard);

        Content = outer;
        IsTabStop = false;

        Loaded += (_, _) =>
        {
            _foldedSpeakGlide.RefreshItems();
            _toolGlide.RefreshItems();
            Refresh();
        };
        ActualThemeChanged += (_, _) => ApplyTheme();

        Refresh();
    }

    public void FocusEditor()
    {
        if (_model.IsTextOpen)
        {
            _editor.Focus(FocusState.Programmatic);
            _editor.SelectionStart = _editor.Text.Length;
            _editor.SelectionLength = 0;
        }
    }

    public void Refresh()
    {
        bool open = _model.IsTextOpen;
        _openCard.Visibility = open ? Visibility.Visible : Visibility.Collapsed;
        _foldedRoot.Visibility = open ? Visibility.Collapsed : Visibility.Visible;

        if (open)
        {
            if (!_isComposing && !string.Equals(_editor.Text, _model.Text, StringComparison.Ordinal))
            {
                _syncingText = true;
                try
                {
                    _editor.Text = _model.Text;
                    _editor.SelectionStart = _editor.Text.Length;
                    _editor.SelectionLength = 0;
                }
                finally
                {
                    _syncingText = false;
                }
            }

            if (Math.Abs(_editor.FontSize - _model.TextSize) > 0.05)
            {
                _editor.FontSize = _model.TextSize;
            }

            bool isTooLong = _model.IsTooLong;
            _tooLongHint.Visibility = isTooLong ? Visibility.Visible : Visibility.Collapsed;
            if (isTooLong)
            {
                _tooLongHint.Update(
                    $"{PanelUi.FormatCount(_model.Text.Length)} characters. Legato takes up to {PanelUi.FormatCount(DeskLimits.Characters)} at once.",
                    Tone.Warning);
            }

            bool blank = _model.IsBlank;
            _screenButton.Visibility = blank ? Visibility.Visible : Visibility.Collapsed;
            _openSpeak.Visibility = blank ? Visibility.Collapsed : Visibility.Visible;
            _clearButton.Visibility = blank ? Visibility.Collapsed : Visibility.Visible;
            _collapseButton.Visibility = !blank && _model.Work is not null ? Visibility.Visible : Visibility.Collapsed;
            _openSpeak.Refresh();

            _startButton.IsEnabled = _model.CanStart;
        }
        else
        {
            string sample = _model.Text.Length > 400 ? _model.Text[..400] : _model.Text;
            _foldedText.Text = PanelUi.WordsLine(sample);

            bool textRtl = IsDetectedRtl(_model.Detected);
            bool along = textRtl == (FlowDirection == FlowDirection.RightToLeft);
            _foldedText.HorizontalAlignment = along ? HorizontalAlignment.Left : HorizontalAlignment.Right;
            _foldedFade.HorizontalAlignment = along ? HorizontalAlignment.Right : HorizontalAlignment.Left;
            _foldedSpeak.Refresh();
        }

        ApplyTheme();
    }

    private void OnEditorTextChanged(object sender, TextChangedEventArgs e)
    {
        if (_syncingText || _isComposing) return;
        if (!string.Equals(_model.Text, _editor.Text, StringComparison.Ordinal))
        {
            _model.Text = _editor.Text;
        }
    }

    private void OnEditorPreviewKeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (_isComposing) return;

        if (e.Key == VirtualKey.Enter)
        {
            bool shift = (InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Shift) & CoreVirtualKeyStates.Down) == CoreVirtualKeyStates.Down;
            bool ctrl = (InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Control) & CoreVirtualKeyStates.Down) == CoreVirtualKeyStates.Down;
            if (!shift && !ctrl)
            {
                e.Handled = true;
                _model.Start();
            }
        }
    }

    private void OnEditorPaste(object sender, TextControlPasteEventArgs e)
    {
        try
        {
            DataPackageView data = Clipboard.GetContent();
            // Intercept files or bitmap-only pastes so OCR / file extraction runs automatically.
            bool hasFiles = data.Contains(StandardDataFormats.StorageItems);
            bool hasBitmapOnly = data.Contains(StandardDataFormats.Bitmap) && !data.Contains(StandardDataFormats.Text);
            if (hasFiles || hasBitmapOnly)
            {
                e.Handled = true;
                _ = _model.TakeClipboardAsync();
            }
        }
        catch
        {
            // Fall back to default paste.
        }
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;

        _foldedText.Foreground = ArcTheme.SecondaryBrush(theme);
        Color raised = ArcTheme.Raised(theme);
        Color raisedClear = Color.FromArgb(0, raised.R, raised.G, raised.B);
        bool fadeOnRight = _foldedFade.HorizontalAlignment == HorizontalAlignment.Right;
        _foldedFade.Background = new LinearGradientBrush
        {
            StartPoint = new Point(fadeOnRight ? 0 : 1, 0.5),
            EndPoint = new Point(fadeOnRight ? 1 : 0, 0.5),
            GradientStops =
            {
                new GradientStop { Color = raisedClear, Offset = 0.0 },
                new GradientStop { Color = raised, Offset = 1.0 },
            },
        };

        _openCard.Background = ArcTheme.RaisedWellBrush(theme);
        _editor.Foreground = ArcTheme.ForegroundBrush(theme);
        _editor.PlaceholderForeground = ArcTheme.TertiaryBrush(theme);

        bool isOn = _model.CanStart;
        bool isNew = _model.IsChanged || _model.Work is null;
        bool isDark = isOn && isNew;

        _startCircle.Background = isDark ? ArcTheme.ForegroundBrush(theme) : ArcTheme.HoverBrush(theme);
        _startIcon.Foreground = isDark
            ? ArcTheme.BackgroundBrush(theme)
            : isOn
                ? ArcTheme.SecondaryBrush(theme)
                : ArcTheme.TertiaryBrush(theme);
    }

    private static bool IsDetectedRtl(string? tag)
    {
        if (string.IsNullOrWhiteSpace(tag)) return false;
        try
        {
            return CultureInfo.GetCultureInfo(tag).TextInfo.IsRightToLeft;
        }
        catch
        {
            return false;
        }
    }
}
