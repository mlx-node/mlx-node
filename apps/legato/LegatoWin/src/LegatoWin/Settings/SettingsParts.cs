#nullable enable

using System;
using System.Collections.Generic;
using System.Numerics;
using System.Threading.Tasks;
using LegatoCore.Engine;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.AppState;
using LegatoWin.Design;
using LegatoWin.Windows;
using Microsoft.UI;
using Microsoft.UI.Text;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Automation.Peers;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Windows.Graphics;
using Windows.System;
using Windows.UI;
using WinRT.Interop;

namespace LegatoWin.Settings;

public enum ArcButtonKind
{
    Primary,
    Secondary,
    Plain,
    Danger,
    Quiet,
}

public static class ToneConversionExtensions
{
    public static ArcTone ToArcTone(this Tone tone) => tone switch
    {
        Tone.Success => ArcTone.Success,
        Tone.Warning => ArcTone.Warning,
        Tone.Danger => ArcTone.Danger,
        Tone.Info => ArcTone.Info,
        Tone.Violet => ArcTone.Violet,
        _ => ArcTone.Neutral,
    };
}

/// <summary>
/// Shared UI factories and window chrome helpers for Settings, Setup, and Pair windows.
/// </summary>
public static class ArcUi
{
    public static Button CreateButton(string text, ArcButtonKind kind = ArcButtonKind.Secondary, Action? onClick = null)
    {
        var button = new Button { Content = text };
        ApplyButtonStyle(button, kind);
        if (onClick is not null)
        {
            button.Click += (_, _) => onClick();
        }
        return button;
    }

    public static Button CreateButton(UIElement content, ArcButtonKind kind = ArcButtonKind.Secondary, Action? onClick = null)
    {
        var button = new Button { Content = content };
        ApplyButtonStyle(button, kind);
        if (onClick is not null)
        {
            button.Click += (_, _) => onClick();
        }
        return button;
    }

    public static void ApplyButtonStyle(Button button, ArcButtonKind kind)
    {
        string key = kind switch
        {
            ArcButtonKind.Primary => "ArcPrimaryButtonStyle",
            ArcButtonKind.Secondary => "ArcSecondaryButtonStyle",
            ArcButtonKind.Plain => "ArcPlainButtonStyle",
            ArcButtonKind.Danger => "ArcDangerButtonStyle",
            ArcButtonKind.Quiet => "ArcQuietButtonStyle",
            _ => "ArcSecondaryButtonStyle",
        };

        if (Application.Current?.Resources.TryGetValue(key, out object? obj) == true && obj is Style style)
        {
            button.Style = style;
        }
        button.UseSystemFocusVisuals = false;
        ArcFocusRing.SetRadius(button, ArcTheme.ControlRadius);
    }

    public static Button CreateIconButton(string accessibleName, string symbol, double iconSize = 14, Action? onClick = null)
    {
        var icon = new LegatoIcon(symbol, iconSize);
        var button = new Button
        {
            Width = ArcTheme.Reach,
            Height = ArcTheme.Reach,
            MinWidth = ArcTheme.Reach,
            MinHeight = ArcTheme.Reach,
            Padding = new Thickness(0),
            Content = icon,
            CornerRadius = new CornerRadius(6),
            UseSystemFocusVisuals = false,
        };
        ApplyButtonStyle(button, ArcButtonKind.Plain);
        button.Width = ArcTheme.Reach;
        button.Height = ArcTheme.Reach;
        button.MinWidth = ArcTheme.Reach;
        button.MinHeight = ArcTheme.Reach;
        button.Padding = new Thickness(0);
        ArcFocusRing.SetRadius(button, 6);
        AutomationProperties.SetName(button, accessibleName);
        ToolTipService.SetToolTip(button, accessibleName);

        void SyncTheme()
        {
            icon.Foreground = ArcTheme.TertiaryBrush(button.ActualTheme);
        }

        button.ActualThemeChanged += (_, _) => SyncTheme();
        SyncTheme();

        if (onClick is not null)
        {
            button.Click += (_, _) => onClick();
        }
        return button;
    }

    public static ProgressRing CreateSpinner(double size = 16)
    {
        var ring = new ProgressRing
        {
            Width = size,
            Height = size,
            IsActive = true,
            VerticalAlignment = VerticalAlignment.Center,
            HorizontalAlignment = HorizontalAlignment.Center,
        };
        void Sync() => ring.Foreground = ArcTheme.SecondaryBrush(ring.ActualTheme);
        ring.ActualThemeChanged += (_, _) => Sync();
        Sync();
        return ring;
    }

    public static TextBlock CreateGroupLabel(string title)
    {
        var tb = new TextBlock
        {
            Text = title,
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            Margin = new Thickness(4, 0, 4, 0),
        };
        AutomationProperties.SetHeadingLevel(tb, AutomationHeadingLevel.Level3);
        void Sync() => tb.Foreground = ArcTheme.SecondaryBrush(tb.ActualTheme);
        tb.ActualThemeChanged += (_, _) => Sync();
        Sync();
        return tb;
    }

    public static Button CreateButtonRow(string title, string symbol, Action onClick, bool isDanger = false)
    {
        var icon = new LegatoIcon(symbol, 16) { VerticalAlignment = VerticalAlignment.Center };
        var label = new TextBlock
        {
            Text = title,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            VerticalAlignment = VerticalAlignment.Center,
        };

        var row = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 10,
            VerticalAlignment = VerticalAlignment.Center,
        };
        row.Children.Add(icon);
        row.Children.Add(label);

        var border = new Border
        {
            MinHeight = 42,
            Padding = new Thickness(14, 9, 14, 9),
            Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
            Child = row,
        };

        var button = new Button
        {
            Content = border,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            HorizontalContentAlignment = HorizontalAlignment.Stretch,
            UseSystemFocusVisuals = false,
        };
        ApplyButtonStyle(button, ArcButtonKind.Quiet);
        ArcFocusRing.SetRadius(button, ArcTheme.ControlRadius);
        AutomationProperties.SetName(button, title);

        bool isHovered = false;
        bool isPressed = false;

        void Sync()
        {
            ElementTheme theme = button.ActualTheme;
            SolidColorBrush fg = isDanger ? ArcTheme.DangerBrush(theme) : ArcTheme.ForegroundBrush(theme);
            icon.Foreground = isDanger ? ArcTheme.DangerBrush(theme) : ArcTheme.SecondaryBrush(theme);
            label.Foreground = fg;

            if (!button.IsEnabled)
                border.Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
            else if (isPressed)
                border.Background = ArcTheme.PressedBrush(theme);
            else if (isHovered)
                border.Background = ArcTheme.HoverBrush(theme);
            else
                border.Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
        }

        button.PointerEntered += (_, _) => { isHovered = true; Sync(); };
        button.PointerExited += (_, _) => { isHovered = false; isPressed = false; Sync(); };
        button.PointerPressed += (_, _) => { isPressed = true; Sync(); };
        button.PointerReleased += (_, _) => { isPressed = false; Sync(); };
        button.ActualThemeChanged += (_, _) => Sync();
        button.IsEnabledChanged += (_, _) => Sync();
        button.Click += (_, _) => onClick();
        Sync();
        return button;
    }

    public static Grid CreateNumberedStep(int number, string text)
    {
        var numText = new TextBlock
        {
            Text = number.ToString(),
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Caption),
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
        };

        var circle = new Border
        {
            Width = 20,
            Height = 20,
            CornerRadius = new CornerRadius(10),
            VerticalAlignment = VerticalAlignment.Top,
            Margin = new Thickness(0, 1, 0, 0),
            Child = numText,
        };

        var body = new TextBlock
        {
            Text = text,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            TextWrapping = TextWrapping.Wrap,
            VerticalAlignment = VerticalAlignment.Center,
        };

        var grid = new Grid { ColumnSpacing = 10 };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        Grid.SetColumn(circle, 0);
        Grid.SetColumn(body, 1);
        grid.Children.Add(circle);
        grid.Children.Add(body);

        void Sync()
        {
            ElementTheme theme = grid.ActualTheme;
            circle.Background = ArcTheme.ToneFillBrush(ArcTone.Neutral, theme);
            numText.Foreground = ArcTheme.ToneInkBrush(ArcTone.Neutral, theme);
            body.Foreground = ArcTheme.ForegroundBrush(theme);
        }

        grid.ActualThemeChanged += (_, _) => Sync();
        Sync();
        return grid;
    }

    public static Border CreateCard(UIElement child, double radius = ArcTheme.CardRadius, bool muted = false)
    {
        var border = new Border
        {
            CornerRadius = new CornerRadius(radius),
            BorderThickness = new Thickness(1),
            Child = child,
        };
        void Sync()
        {
            ElementTheme theme = border.ActualTheme;
            border.Background = muted ? ArcTheme.MutedBrush(theme) : ArcTheme.SurfaceBrush(theme);
            border.BorderBrush = ArcTheme.BorderBrush(theme);
        }
        border.ActualThemeChanged += (_, _) => Sync();
        Sync();
        return border;
    }

    public static void OpenUri(Uri? uri)
    {
        if (uri is null) return;
        _ = Launcher.LaunchUriAsync(uri);
    }

    public static void OpenUri(string uriString)
    {
        if (Uri.TryCreate(uriString, UriKind.Absolute, out Uri? uri))
        {
            OpenUri(uri);
        }
    }

    public static AppWindow ConfigureWindow(
        Window window,
        FrameworkElement root,
        UIElement? titleBarDragElement,
        int widthDip,
        int heightDip,
        int minWidthDip,
        int minHeightDip,
        bool resizable = true,
        bool maximizable = true,
        bool minimizable = true)
    {
        window.ExtendsContentIntoTitleBar = true;
        if (titleBarDragElement is not null)
        {
            window.SetTitleBar(titleBarDragElement);
        }

        IntPtr hwnd = WindowNative.GetWindowHandle(window);
        Microsoft.UI.WindowId windowId = Win32Interop.GetWindowIdFromWindow(hwnd);
        AppWindow appWindow = AppWindow.GetFromWindowId(windowId);

        double scale = DeskPanelWindow.GetWindowDpiScale(hwnd);
        int physW = (int)Math.Round(widthDip * scale);
        int physH = (int)Math.Round(heightDip * scale);

        if (appWindow.Presenter is OverlappedPresenter presenter)
        {
            presenter.IsResizable = resizable;
            presenter.IsMaximizable = maximizable;
            presenter.IsMinimizable = minimizable;
            presenter.PreferredMinimumWidth = (int)Math.Round(minWidthDip * scale);
            presenter.PreferredMinimumHeight = (int)Math.Round(minHeightDip * scale);
        }

        appWindow.Resize(new SizeInt32(physW, physH));

        // Center on the primary / current monitor work area
        RectF workArea = DeskPanelWindow.GetWorkAreaDipForWindow(hwnd);
        int x = (int)Math.Round((workArea.MinX + Math.Max(0, (workArea.Width - widthDip) / 2.0)) * scale);
        int y = (int)Math.Round((workArea.MinY + Math.Max(0, (workArea.Height - heightDip) / 2.0)) * scale);
        appWindow.Move(new PointInt32(x, y));

        KeyboardFocusTracker.Shared.Attach(root);

        void SyncTitleBar()
        {
            if (!AppWindowTitleBar.IsCustomizationSupported()) return;
            AppWindowTitleBar bar = appWindow.TitleBar;
            ElementTheme theme = root.ActualTheme;
            Color transparent = Color.FromArgb(0, 0, 0, 0);
            bar.ButtonBackgroundColor = transparent;
            bar.ButtonInactiveBackgroundColor = transparent;
            bar.ButtonForegroundColor = ArcTheme.Foreground(theme);
            bar.ButtonInactiveForegroundColor = ArcTheme.Tertiary(theme);
            bar.ButtonHoverBackgroundColor = ArcTheme.Hover(theme);
            bar.ButtonHoverForegroundColor = ArcTheme.Foreground(theme);
            bar.ButtonPressedBackgroundColor = ArcTheme.Pressed(theme);
            bar.ButtonPressedForegroundColor = ArcTheme.Foreground(theme);
        }

        root.ActualThemeChanged += (_, _) => SyncTitleBar();
        root.Loaded += (_, _) => SyncTitleBar();
        SyncTitleBar();

        return appWindow;
    }

    public static async Task<ContentDialogResult> ShowConfirmDialogAsync(
        XamlRoot? xamlRoot,
        string title,
        string message,
        string primaryText,
        string closeText = "Cancel",
        bool isDanger = false)
    {
        if (xamlRoot is null) return ContentDialogResult.None;

        var dialog = new ContentDialog
        {
            XamlRoot = xamlRoot,
            Title = title,
            Content = new TextBlock
            {
                Text = message,
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(ArcTextStyle.Callout),
                TextWrapping = TextWrapping.Wrap,
            },
            PrimaryButtonText = primaryText,
            CloseButtonText = closeText,
            DefaultButton = isDanger ? ContentDialogButton.Close : ContentDialogButton.Primary,
        };

        if (isDanger &&
            Application.Current?.Resources.TryGetValue("ArcDangerButtonStyle", out object? dangerObj) == true &&
            dangerObj is Style dangerStyle)
        {
            dialog.PrimaryButtonStyle = dangerStyle;
        }
        else if (Application.Current?.Resources.TryGetValue("ArcPrimaryButtonStyle", out object? primaryObj) == true &&
                 primaryObj is Style primaryStyle)
        {
            dialog.PrimaryButtonStyle = primaryStyle;
        }

        if (Application.Current?.Resources.TryGetValue("ArcSecondaryButtonStyle", out object? secObj) == true &&
            secObj is Style secStyle)
        {
            dialog.CloseButtonStyle = secStyle;
        }

        try
        {
            return await dialog.ShowAsync();
        }
        catch
        {
            return ContentDialogResult.None;
        }
    }

    public static string FormatClock(int totalSeconds)
    {
        int clamped = Math.Max(0, totalSeconds);
        int minutes = clamped / 60;
        int seconds = clamped % 60;
        return $"{minutes}:{seconds:D2}";
    }
}

/// <summary>
/// Scrollable settings page layout matching SettingsParts.swift SettingsPageBody:
/// MaxWidth 640 centered, padding h:28 top:4 bottom:32, spacing 24, optional intro.
/// </summary>
public sealed class SettingsPageBody : UserControl
{
    private readonly ScrollViewer _scroll;
    private readonly StackPanel _stack;
    private readonly TextBlock _introBlock;

    public string? Intro
    {
        get => _introBlock.Text;
        set
        {
            _introBlock.Text = value ?? string.Empty;
            _introBlock.Visibility = string.IsNullOrWhiteSpace(value) ? Visibility.Collapsed : Visibility.Visible;
        }
    }

    public UIElementCollection BodyChildren => _stack.Children;

    public SettingsPageBody(string? intro = null)
    {
        _introBlock = new TextBlock
        {
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            TextWrapping = TextWrapping.Wrap,
            Margin = new Thickness(4, 0, 4, 0),
            Visibility = Visibility.Collapsed,
        };

        _stack = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 24,
            MaxWidth = 640,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            Padding = new Thickness(28, 4, 28, 32),
        };
        _stack.Children.Add(_introBlock);

        var centerWrapper = new Grid
        {
            HorizontalAlignment = HorizontalAlignment.Stretch,
        };
        centerWrapper.Children.Add(_stack);

        _scroll = new ScrollViewer
        {
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled,
            Content = centerWrapper,
        };

        Content = _scroll;
        Intro = intro;

        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    public void Add(UIElement element) => _stack.Children.Add(element);

    private void ApplyTheme()
    {
        _introBlock.Foreground = ArcTheme.SecondaryBrush(ActualTheme);
    }
}

/// <summary>
/// A setting row: minHeight 42, padding h:14 v:9, title + optional footnote detail on left, control on right.
/// Ported 1:1 from SettingsParts.swift SettingRow.
/// </summary>
public sealed class SettingRow : UserControl
{
    private readonly Grid _grid;
    private readonly StackPanel _words;
    private readonly TextBlock _titleBlock;
    private readonly TextBlock _detailBlock;
    private readonly ContentPresenter _controlPresenter;

    public string Title
    {
        get => _titleBlock.Text;
        set => _titleBlock.Text = value ?? string.Empty;
    }

    public string? Detail
    {
        get => _detailBlock.Text;
        set
        {
            _detailBlock.Text = value ?? string.Empty;
            _detailBlock.Visibility = string.IsNullOrWhiteSpace(value) ? Visibility.Collapsed : Visibility.Visible;
        }
    }

    public UIElement? Control
    {
        get => _controlPresenter.Content as UIElement;
        set
        {
            _controlPresenter.Content = value;
            _controlPresenter.Visibility = value is null ? Visibility.Collapsed : Visibility.Visible;
        }
    }

    public SettingRow(string title = "", string? detail = null, UIElement? control = null)
    {
        _titleBlock = new TextBlock
        {
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            TextWrapping = TextWrapping.Wrap,
        };

        _detailBlock = new TextBlock
        {
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            TextWrapping = TextWrapping.Wrap,
            Visibility = Visibility.Collapsed,
        };

        _words = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 2,
            VerticalAlignment = VerticalAlignment.Center,
        };
        _words.Children.Add(_titleBlock);
        _words.Children.Add(_detailBlock);

        _controlPresenter = new ContentPresenter
        {
            VerticalAlignment = VerticalAlignment.Center,
            HorizontalAlignment = HorizontalAlignment.Right,
        };

        _grid = new Grid
        {
            MinHeight = 42,
            Padding = new Thickness(14, 9, 14, 9),
            ColumnSpacing = 16,
        };
        _grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        _grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        Grid.SetColumn(_words, 0);
        Grid.SetColumn(_controlPresenter, 1);
        _grid.Children.Add(_words);
        _grid.Children.Add(_controlPresenter);

        Content = _grid;
        Title = title;
        Detail = detail;
        Control = control;

        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _titleBlock.Foreground = ArcTheme.ForegroundBrush(theme);
        _detailBlock.Foreground = ArcTheme.SecondaryBrush(theme);
    }
}

/// <summary>
/// A toggle switch row using DeskSwitch, ported 1:1 from SettingsParts.swift SwitchRow.
/// </summary>
public sealed class SwitchRow : UserControl
{
    private readonly DeskSwitch _switch;

    public string Title
    {
        get => _switch.Header ?? string.Empty;
        set => _switch.Header = value;
    }

    public string? Detail
    {
        get => _switch.Description;
        set => _switch.Description = value;
    }

    public bool IsOn
    {
        get => _switch.IsOn;
        set => _switch.IsOn = value;
    }

    public DeskSwitch Switch => _switch;

    public event EventHandler<bool>? Toggled;

    public SwitchRow(string title = "", string? detail = null, bool isOn = false, Action<bool>? onToggled = null)
    {
        _switch = new DeskSwitch
        {
            Header = title,
            Description = detail,
            IsOn = isOn,
            Padding = new Thickness(0),
        };
        _switch.Toggled += (_, v) =>
        {
            Toggled?.Invoke(this, v);
            onToggled?.Invoke(v);
        };

        var host = new Border
        {
            MinHeight = 42,
            Padding = new Thickness(14, 7, 14, 7),
            Child = _switch,
        };
        Content = host;
    }

    public void SetSilently(bool value, Action? suppressFlag = null)
    {
        suppressFlag?.Invoke();
        if (_switch.IsOn != value)
        {
            _switch.IsOn = value;
        }
    }
}

/// <summary>
/// Auto-growing multiline TextBox with CardRadius (20) border and focus highlight.
/// Ported 1:1 from SettingsParts.swift TextArea.
/// </summary>
public sealed class TextArea : UserControl
{
    private readonly Border _border;
    private readonly TextBox _textBox;
    private bool _isFocused;

    public string Text
    {
        get => _textBox.Text;
        set
        {
            if (_textBox.Text != value)
            {
                _textBox.Text = value ?? string.Empty;
            }
        }
    }

    public string PlaceholderText
    {
        get => _textBox.PlaceholderText;
        set => _textBox.PlaceholderText = value ?? string.Empty;
    }

    public TextBox InnerTextBox => _textBox;

    public event EventHandler<string>? TextChanged;

    public TextArea(string label = "", string prompt = "", string text = "", double minHeight = 72)
    {
        _textBox = new TextBox
        {
            AcceptsReturn = true,
            TextWrapping = TextWrapping.Wrap,
            Text = text,
            PlaceholderText = prompt,
            MinHeight = minHeight,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            BorderThickness = new Thickness(0),
            Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
            Padding = new Thickness(12, 11, 12, 11),
            HorizontalAlignment = HorizontalAlignment.Stretch,
            UseSystemFocusVisuals = false,
        };
        AutomationProperties.SetName(_textBox, label);

        // Remove WinUI default TextBox chrome borders on focus/pointer-over
        _textBox.Resources["TextControlBorderBrush"] = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
        _textBox.Resources["TextControlBorderBrushPointerOver"] = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
        _textBox.Resources["TextControlBorderBrushFocused"] = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
        _textBox.Resources["TextControlBackground"] = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
        _textBox.Resources["TextControlBackgroundPointerOver"] = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
        _textBox.Resources["TextControlBackgroundFocused"] = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));

        _border = new Border
        {
            CornerRadius = new CornerRadius(ArcTheme.CardRadius),
            BorderThickness = new Thickness(1),
            Child = _textBox,
        };

        Content = _border;

        _textBox.GotFocus += (_, _) => { _isFocused = true; ApplyTheme(); };
        _textBox.LostFocus += (_, _) => { _isFocused = false; ApplyTheme(); };
        _textBox.TextChanged += (_, _) => TextChanged?.Invoke(this, _textBox.Text);
        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _border.Background = ArcTheme.SurfaceBrush(theme);
        _border.BorderBrush = _isFocused ? ArcTheme.FocusBrush(theme) : ArcTheme.BorderBrush(theme);
        _textBox.Foreground = ArcTheme.ForegroundBrush(theme);
        _textBox.PlaceholderForeground = ArcTheme.TertiaryBrush(theme);
    }
}

/// <summary>
/// Single-line input container: radius 10 (ControlRadius), BorderStrong (or Danger), focus highlight, optional trailing end element.
/// Ported 1:1 from SettingsParts.swift FieldBox.
/// </summary>
public sealed class FieldBox : UserControl
{
    private readonly Border _border;
    private readonly Grid _grid;
    private readonly ContentPresenter _fieldHost;
    private readonly ContentPresenter _endHost;
    private bool _isFocused;
    private bool _isDanger;

    public bool IsDanger
    {
        get => _isDanger;
        set
        {
            if (_isDanger == value) return;
            _isDanger = value;
            ApplyTheme();
        }
    }

    public UIElement? Field
    {
        get => _fieldHost.Content as UIElement;
        set
        {
            DetachFocus(_fieldHost.Content as UIElement);
            _fieldHost.Content = value;
            AttachFocus(value);
        }
    }

    public UIElement? End
    {
        get => _endHost.Content as UIElement;
        set
        {
            _endHost.Content = value;
            _endHost.Visibility = value is null ? Visibility.Collapsed : Visibility.Visible;
        }
    }

    public FieldBox(UIElement? field = null, UIElement? end = null, bool isDanger = false)
    {
        _isDanger = isDanger;

        _fieldHost = new ContentPresenter
        {
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Center,
        };

        _endHost = new ContentPresenter
        {
            VerticalAlignment = VerticalAlignment.Center,
            HorizontalAlignment = HorizontalAlignment.Right,
            Visibility = Visibility.Collapsed,
        };

        _grid = new Grid
        {
            MinHeight = 36,
            Padding = new Thickness(10, 0, 4, 0),
            ColumnSpacing = 4,
        };
        _grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        _grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        Grid.SetColumn(_fieldHost, 0);
        Grid.SetColumn(_endHost, 1);
        _grid.Children.Add(_fieldHost);
        _grid.Children.Add(_endHost);

        _border = new Border
        {
            CornerRadius = new CornerRadius(ArcTheme.ControlRadius),
            BorderThickness = new Thickness(1),
            Child = _grid,
        };

        Content = _border;
        Field = field;
        End = end;

        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    public static TextBox CreatePlainTextBox(string placeholder, string accessibleName, bool isCode = false)
    {
        var tb = new TextBox
        {
            PlaceholderText = placeholder,
            FontFamily = isCode ? ArcFonts.CodeRegular : ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            BorderThickness = new Thickness(0),
            Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
            Padding = new Thickness(2, 6, 2, 6),
            VerticalAlignment = VerticalAlignment.Center,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            UseSystemFocusVisuals = false,
        };
        StripInputChrome(tb);
        AutomationProperties.SetName(tb, accessibleName);
        return tb;
    }

    public static PasswordBox CreatePlainPasswordBox(string placeholder, string accessibleName)
    {
        var pb = new PasswordBox
        {
            PlaceholderText = placeholder,
            FontFamily = ArcFonts.CodeRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            BorderThickness = new Thickness(0),
            Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
            Padding = new Thickness(2, 6, 2, 6),
            VerticalAlignment = VerticalAlignment.Center,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            PasswordRevealMode = PasswordRevealMode.Hidden,
            UseSystemFocusVisuals = false,
        };
        StripInputChrome(pb);
        AutomationProperties.SetName(pb, accessibleName);
        return pb;
    }

    public static void StripInputChrome(Control control)
    {
        var clear = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
        control.Resources["TextControlBorderBrush"] = clear;
        control.Resources["TextControlBorderBrushPointerOver"] = clear;
        control.Resources["TextControlBorderBrushFocused"] = clear;
        control.Resources["TextControlBorderBrushDisabled"] = clear;
        control.Resources["TextControlBackground"] = clear;
        control.Resources["TextControlBackgroundPointerOver"] = clear;
        control.Resources["TextControlBackgroundFocused"] = clear;
        control.Resources["TextControlBackgroundDisabled"] = clear;
    }

    private void AttachFocus(UIElement? el)
    {
        if (el is null) return;
        el.GotFocus += OnFieldGotFocus;
        el.LostFocus += OnFieldLostFocus;
    }

    private void DetachFocus(UIElement? el)
    {
        if (el is null) return;
        el.GotFocus -= OnFieldGotFocus;
        el.LostFocus -= OnFieldLostFocus;
    }

    private void OnFieldGotFocus(object sender, RoutedEventArgs e)
    {
        _isFocused = true;
        ApplyTheme();
    }

    private void OnFieldLostFocus(object sender, RoutedEventArgs e)
    {
        _isFocused = false;
        ApplyTheme();
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _border.Background = ArcTheme.SurfaceBrush(theme);
        _border.BorderBrush = _isDanger
            ? ArcTheme.DangerBrush(theme)
            : (_isFocused ? ArcTheme.FocusBrush(theme) : ArcTheme.BorderStrongBrush(theme));
    }
}

/// <summary>
/// Indented detail container below a row inside a RowGroup.
/// </summary>
public sealed class RowDetails : UserControl
{
    private readonly StackPanel _stack;

    public UIElementCollection DetailsChildren => _stack.Children;

    public RowDetails(params UIElement[] children)
    {
        _stack = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 12,
            Padding = new Thickness(14),
            HorizontalAlignment = HorizontalAlignment.Stretch,
        };
        foreach (UIElement c in children)
        {
            _stack.Children.Add(c);
        }
        Content = _stack;
    }
}

/// <summary>
/// Secondary button that navigates the Settings window to another SettingsPage.
/// </summary>
public sealed class PageLink : UserControl
{
    public PageLink(string title, SettingsPage page, DeskModel app)
    {
        Content = ArcUi.CreateButton(title, ArcButtonKind.Secondary, () => app.SettingsPage = page);
    }
}

/// <summary>
/// Warning-tinted card (CardRadius 20) containing a ProblemLine and action buttons on crisp Surface pills.
/// Ported 1:1 from SettingsParts.swift HintCard.
/// </summary>
public sealed class HintCard : UserControl
{
    private readonly Border _card;
    private readonly ProblemLine _problemLine;
    private readonly StackPanel _buttonsPanel;

    public string Text
    {
        get => _problemLine.Text;
        set => _problemLine.Text = value;
    }

    public HintCard(string text, params UIElement[] actions)
    {
        _problemLine = new ProblemLine
        {
            Text = text,
            Tone = ArcTone.Warning,
            VerticalAlignment = VerticalAlignment.Center,
        };

        _buttonsPanel = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
            VerticalAlignment = VerticalAlignment.Center,
        };

        foreach (UIElement action in actions)
        {
            _buttonsPanel.Children.Add(WrapActionButton(action));
        }

        var grid = new Grid { ColumnSpacing = 12 };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        Grid.SetColumn(_problemLine, 0);
        Grid.SetColumn(_buttonsPanel, 1);
        grid.Children.Add(_problemLine);
        grid.Children.Add(_buttonsPanel);

        _card = new Border
        {
            CornerRadius = new CornerRadius(ArcTheme.CardRadius),
            Padding = new Thickness(12),
            Child = grid,
        };

        Content = _card;
        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    private UIElement WrapActionButton(UIElement action)
    {
        var surface = new Border
        {
            CornerRadius = new CornerRadius(ArcTheme.ControlRadius),
            Child = action,
        };
        void Sync() => surface.Background = ArcTheme.SurfaceBrush(surface.ActualTheme);
        surface.ActualThemeChanged += (_, _) => Sync();
        Sync();
        return surface;
    }

    private void ApplyTheme()
    {
        _card.Background = ArcTone.Warning.FillBrush(ActualTheme);
    }
}

/// <summary>
/// Full-width radio-choice row with RadioMark, title, optional detail, and optional trailing tag badge.
/// Ported 1:1 from Shared/Rows.swift ChoiceRow.
/// </summary>
public sealed class ChoiceRow : UserControl
{
    private readonly Button _button;
    private readonly Border _chrome;
    private readonly RadioMark _radio;
    private readonly TextBlock _titleBlock;
    private readonly TextBlock _detailBlock;
    private readonly ArcBadge _tagBadge;
    private bool _isHovered;
    private bool _isPressed;
    private ArcTone _detailTone = ArcTone.Neutral;

    public bool IsPicked
    {
        get => _radio.IsPicked;
        set
        {
            _radio.IsPicked = value;
            ApplyTheme();
        }
    }

    public string Title
    {
        get => _titleBlock.Text;
        set
        {
            _titleBlock.Text = value ?? string.Empty;
            AutomationProperties.SetName(_button, _titleBlock.Text);
        }
    }

    public string? Detail
    {
        get => _detailBlock.Text;
        set
        {
            _detailBlock.Text = value ?? string.Empty;
            _detailBlock.Visibility = string.IsNullOrWhiteSpace(value) ? Visibility.Collapsed : Visibility.Visible;
        }
    }

    public ArcTone DetailTone
    {
        get => _detailTone;
        set
        {
            _detailTone = value;
            ApplyTheme();
        }
    }

    public string? TagText
    {
        get => _tagBadge.Text;
        set
        {
            _tagBadge.Text = value ?? string.Empty;
            _tagBadge.Visibility = string.IsNullOrWhiteSpace(value) ? Visibility.Collapsed : Visibility.Visible;
        }
    }

    public event EventHandler? Picked;

    public ChoiceRow(
        string title = "",
        string? detail = null,
        bool isPicked = false,
        string? tag = null,
        Action? onPick = null)
    {
        _radio = new RadioMark
        {
            IsPicked = isPicked,
            VerticalAlignment = VerticalAlignment.Top,
            Margin = new Thickness(0, 2, 0, 0),
        };

        _titleBlock = new TextBlock
        {
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            TextWrapping = TextWrapping.Wrap,
        };

        _detailBlock = new TextBlock
        {
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            TextWrapping = TextWrapping.Wrap,
            Visibility = Visibility.Collapsed,
        };

        var words = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 2,
            VerticalAlignment = VerticalAlignment.Center,
        };
        words.Children.Add(_titleBlock);
        words.Children.Add(_detailBlock);

        _tagBadge = new ArcBadge
        {
            VerticalAlignment = VerticalAlignment.Center,
            Visibility = Visibility.Collapsed,
        };

        var grid = new Grid { ColumnSpacing = 10 };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        Grid.SetColumn(_radio, 0);
        Grid.SetColumn(words, 1);
        Grid.SetColumn(_tagBadge, 2);
        grid.Children.Add(_radio);
        grid.Children.Add(words);
        grid.Children.Add(_tagBadge);

        _chrome = new Border
        {
            MinHeight = 42,
            Padding = new Thickness(14, 10, 14, 10),
            Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
            Child = grid,
        };

        _button = new Button
        {
            Content = _chrome,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            HorizontalContentAlignment = HorizontalAlignment.Stretch,
            UseSystemFocusVisuals = false,
        };
        ArcUi.ApplyButtonStyle(_button, ArcButtonKind.Quiet);
        ArcFocusRing.SetRadius(_button, ArcTheme.ControlRadius);
        AutomationProperties.SetName(_button, title);

        _button.Click += (_, _) =>
        {
            Picked?.Invoke(this, EventArgs.Empty);
            onPick?.Invoke();
        };
        _button.PointerEntered += (_, _) => { _isHovered = true; ApplyTheme(); };
        _button.PointerExited += (_, _) => { _isHovered = false; _isPressed = false; ApplyTheme(); };
        _button.PointerPressed += (_, _) => { _isPressed = true; ApplyTheme(); };
        _button.PointerReleased += (_, _) => { _isPressed = false; ApplyTheme(); };

        Content = _button;
        Title = title;
        Detail = detail;
        TagText = tag;

        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _titleBlock.Foreground = ArcTheme.ForegroundBrush(theme);
        _detailBlock.Foreground = _detailTone == ArcTone.Neutral
            ? ArcTheme.SecondaryBrush(theme)
            : ArcTheme.ToneColorBrush(_detailTone, theme);

        if (_isPressed)
            _chrome.Background = ArcTheme.PressedBrush(theme);
        else if (_isHovered)
            _chrome.Background = ArcTheme.HoverBrush(theme);
        else
            _chrome.Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
    }
}

/// <summary>
/// Result of verifying an API key with a cloud provider, ported 1:1 from Shared/KeyAnswer.swift.
/// </summary>
public sealed record KeyAnswer(bool IsGood, string? Note = null, string? RefusedMessage = null)
{
    public static KeyAnswer FromProblem(WritingProblem? problem, Provider provider, bool isSaved = false)
    {
        string end = isSaved ? string.Empty : " The key was not saved.";
        if (problem is null)
        {
            return new KeyAnswer(true);
        }

        return problem.Kind switch
        {
            WritingProblemKind.NoCredit =>
                new KeyAnswer(true, Note: $"The key works, and the account has no credit. Add some at {provider.Company()}."),
            WritingProblemKind.RateLimited or WritingProblemKind.Overloaded =>
                new KeyAnswer(true, Note: $"The key is saved. {provider.DisplayName()} is busy now, so try it in a minute."),
            WritingProblemKind.WrongKey =>
                new KeyAnswer(false, RefusedMessage: $"{provider.DisplayName()} refused this key. Copy the whole key again, or make a new one."),
            WritingProblemKind.Offline =>
                new KeyAnswer(false, RefusedMessage: $"There is no internet connection, so the key could not be checked.{end}"),
            WritingProblemKind.Other =>
                new KeyAnswer(false, RefusedMessage: $"{problem.Message ?? "Could not verify the key."}{end}"),
            _ =>
                new KeyAnswer(false, RefusedMessage: $"{problem.Title()}.{end}"),
        };
    }

    public static async Task<KeyAnswer> AskAsync(
        IWritingEngine engine,
        string key,
        Provider provider,
        bool isSaved = false,
        System.Threading.CancellationToken cancellationToken = default)
    {
        try
        {
            await engine.TestKeyAsync(key, provider, cancellationToken);
            return FromProblem(null, provider, isSaved);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return FromProblem(WritingProblem.FromException(ex), provider, isSaved);
        }
    }
}
