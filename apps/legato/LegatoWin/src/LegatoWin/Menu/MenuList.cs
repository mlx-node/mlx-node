#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.Design;
using LegatoWin.Windows;
using Microsoft.UI.Composition;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Automation.Peers;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Hosting;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Windows.Foundation;
using Windows.UI;

namespace LegatoWin.Menu;

/// <summary>
/// Quiet keyboard shortcut text displayed at the trailing edge of a menu row,
/// ported 1:1 from LegatoMac/Parts/Surface.swift QuietKeys.
/// </summary>
public sealed class QuietKeys : UserControl
{
    public static readonly DependencyProperty KeysProperty = DependencyProperty.Register(
        nameof(Keys),
        typeof(string),
        typeof(QuietKeys),
        new PropertyMetadata(string.Empty, OnKeysChanged));

    public static readonly DependencyProperty UseKeyCapsProperty = DependencyProperty.Register(
        nameof(UseKeyCaps),
        typeof(bool),
        typeof(QuietKeys),
        new PropertyMetadata(false, OnKeysChanged));

    private readonly Grid _host;
    private readonly TextBlock _textBlock;

    public string Keys
    {
        get => (string)GetValue(KeysProperty);
        set => SetValue(KeysProperty, value);
    }

    /// <summary>When true, renders individual <see cref="KeyCapChip"/> badges instead of quiet inline text.</summary>
    public bool UseKeyCaps
    {
        get => (bool)GetValue(UseKeyCapsProperty);
        set => SetValue(UseKeyCapsProperty, value);
    }

    public QuietKeys()
    {
        _textBlock = new TextBlock
        {
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Caption),
            VerticalAlignment = VerticalAlignment.Center,
            IsHitTestVisible = false,
        };

        _host = new Grid
        {
            VerticalAlignment = VerticalAlignment.Center,
            IsHitTestVisible = false,
        };
        _host.Children.Add(_textBlock);

        Content = _host;
        IsTabStop = false;
        IsHitTestVisible = false;
        FlowDirection = FlowDirection.LeftToRight;
        AutomationProperties.SetAccessibilityView(this, AccessibilityView.Raw);

        ActualThemeChanged += (_, _) => UpdateVisual();
        RegisterPropertyChangedCallback(ForegroundProperty, (_, _) => UpdateVisual());
        UpdateVisual();
    }

    public QuietKeys(string keys, bool useKeyCaps = false)
        : this()
    {
        UseKeyCaps = useKeyCaps;
        Keys = keys;
    }

    private static void OnKeysChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is QuietKeys qk) qk.Rebuild();
    }

    private void Rebuild()
    {
        _host.Children.Clear();
        if (UseKeyCaps && !string.IsNullOrWhiteSpace(Keys))
        {
            var panel = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Spacing = 3,
                VerticalAlignment = VerticalAlignment.Center,
                IsHitTestVisible = false,
            };
            foreach (string part in Keys.Split('+', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                panel.Children.Add(new KeyCapChip(part));
            }
            _host.Children.Add(panel);
        }
        else
        {
            _textBlock.Text = Keys ?? string.Empty;
            _host.Children.Add(_textBlock);
        }

        UpdateVisual();
    }

    private void UpdateVisual()
    {
        _textBlock.Foreground = Foreground ?? ArcTheme.TertiaryBrush(ActualTheme);
    }
}

/// <summary>
/// Height room available for a menu on the current screen.
/// </summary>
public sealed class MenuRoom
{
    private double _most;

    public double Most
    {
        get => _most;
        set
        {
            if (Math.Abs(_most - value) < 0.01) return;
            _most = value;
            Changed?.Invoke(this, EventArgs.Empty);
        }
    }

    public event EventHandler? Changed;

    public MenuRoom(double most = double.PositiveInfinity)
    {
        _most = most;
    }
}

/// <summary>
/// Renders the rows of a floating <see cref="DeskMenu"/> with optional search header,
/// <see cref="GlideArea"/> highlight pill, 1px hairline group dividers, soft scroll fades,
/// async loading row, and empty-state message. Ported 1:1 from LegatoMac/Menu/MenuList.swift.
/// </summary>
public sealed class MenuList : UserControl
{
    public const double Radius = 16.0;
    private const double Edge = 5.0;
    private const double DefaultLeastWidth = 180.0;
    private const double RoomyWidth = 280.0;
    private const double MostWidth = 340.0;
    private const double SearchHeight = 38.0;
    private const double RowMinHeight = 30.0;
    private const double FadeHeight = 18.0;

    private readonly MenuModel _model;
    private readonly double _leastWidth;
    private readonly MenuRoom _room;
    private readonly Action<MenuRow> _pick;
    private readonly Func<string, ImageSource?>? _appIconResolver;

    private readonly Grid _root;
    private readonly Grid? _searchRow;
    private readonly TextBox? _searchBox;
    private readonly LegatoIcon? _searchIcon;
    private readonly Border? _searchDivider;
    private readonly Grid _scrollContainer;
    private readonly ScrollViewer _scrollViewer;
    private readonly GlideArea _glideArea;
    private readonly StackPanel _rowsPanel;
    private readonly Border _topFade;
    private readonly Border _bottomFade;

    private readonly Dictionary<object, FrameworkElement> _rowElements = new();
    private readonly List<Border> _groupDividers = new();
    private readonly List<TextBlock> _groupCaptions = new();
    private readonly List<TextBlock> _statusLines = new();

    private double _lockedWidth;
    private double _measuredRowsHeight;
    private PointF? _restingCursor;
    private bool _hasScrolledInitial;
    private bool _topFadeVisible;
    private bool _bottomFadeVisible;

    /// <summary>The search <see cref="TextBox"/> if the menu has a search prompt; otherwise null.</summary>
    public TextBox? SearchBox => _searchBox;

    /// <summary>Raised when the preferred content height changes (e.g. search filtering or async rows added).</summary>
    public event EventHandler? PreferredSizeChanged;

    public MenuList(
        MenuModel model,
        double leastWidth = DefaultLeastWidth,
        MenuRoom? room = null,
        Action<MenuRow>? pick = null,
        Func<string, ImageSource?>? appIconResolver = null)
    {
        _model = model;
        _leastWidth = Math.Max(DefaultLeastWidth, leastWidth);
        _room = room ?? new MenuRoom();
        _pick = pick ?? (row => row.Pick());
        _appIconResolver = appIconResolver;

        _root = new Grid();
        _root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        _root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        _root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });

        if (_model.Prompt is { } prompt)
        {
            _searchIcon = new LegatoIcon("magnifyingglass", 14)
            {
                VerticalAlignment = VerticalAlignment.Center,
            };

            var transparent = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
            _searchBox = new TextBox
            {
                PlaceholderText = prompt,
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(ArcTextStyle.Callout),
                BorderThickness = new Thickness(0),
                Background = transparent,
                Padding = new Thickness(0, 6, 0, 6),
                MinHeight = 0,
                MinWidth = 0,
                VerticalAlignment = VerticalAlignment.Center,
                HorizontalAlignment = HorizontalAlignment.Stretch,
                UseSystemFocusVisuals = false,
            };
            _searchBox.Resources["TextControlBackgroundPointerOver"] = transparent;
            _searchBox.Resources["TextControlBackgroundFocused"] = transparent;
            _searchBox.Resources["TextControlBorderBrush"] = transparent;
            _searchBox.Resources["TextControlBorderBrushPointerOver"] = transparent;
            _searchBox.Resources["TextControlBorderBrushFocused"] = transparent;
            _searchBox.TextChanged += OnSearchTextChanged;

            _searchRow = new Grid
            {
                Height = SearchHeight,
                Padding = new Thickness(14, 0, 14, 0),
                ColumnSpacing = 10,
            };
            _searchRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            _searchRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            Grid.SetColumn(_searchIcon, 0);
            Grid.SetColumn(_searchBox, 1);
            _searchRow.Children.Add(_searchIcon);
            _searchRow.Children.Add(_searchBox);

            _searchDivider = CreateHairline();
            Grid.SetRow(_searchRow, 0);
            Grid.SetRow(_searchDivider, 1);
            _root.Children.Add(_searchRow);
            _root.Children.Add(_searchDivider);

            _model.Top = SearchHeight + 1.0;
        }
        else
        {
            _model.Top = 0;
        }

        _rowsPanel = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 0,
            HorizontalAlignment = HorizontalAlignment.Stretch,
        };

        _glideArea = new GlideArea
        {
            Radius = Radius - Edge, // 11px
            TracksPointer = false,
            Margin = new Thickness(Edge),
            HorizontalAlignment = HorizontalAlignment.Stretch,
        };
        _glideArea.Children.Add(_rowsPanel);
        _glideArea.PointerExited += OnGlideAreaPointerExited;

        _scrollViewer = new ScrollViewer
        {
            Content = _glideArea,
            HorizontalScrollMode = ScrollMode.Disabled,
            HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled,
            VerticalScrollMode = ScrollMode.Auto,
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            ZoomMode = ZoomMode.Disabled,
        };
        _scrollViewer.ViewChanged += (_, _) =>
        {
            UpdateScrollFades();
            UpdateRowFrames();
        };
        _scrollViewer.SizeChanged += (_, _) =>
        {
            UpdateScrollFades();
            UpdateRowFrames();
        };

        _topFade = new Border
        {
            Height = FadeHeight,
            VerticalAlignment = VerticalAlignment.Top,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            IsHitTestVisible = false,
        };
        ElementCompositionPreview.GetElementVisual(_topFade).Opacity = 0f;

        _bottomFade = new Border
        {
            Height = FadeHeight,
            VerticalAlignment = VerticalAlignment.Bottom,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            IsHitTestVisible = false,
        };
        ElementCompositionPreview.GetElementVisual(_bottomFade).Opacity = 0f;

        _scrollContainer = new Grid();
        _scrollContainer.Children.Add(_scrollViewer);
        _scrollContainer.Children.Add(_topFade);
        _scrollContainer.Children.Add(_bottomFade);

        Grid.SetRow(_scrollContainer, 2);
        _root.Children.Add(_scrollContainer);

        Content = _root;
        FontFamily = ArcFonts.UiRegular;
        FontSize = ArcFonts.Size(ArcTextStyle.Body);

        _room.Changed += (_, _) => UpdateScrollHeight();
        Loaded += OnLoaded;
        ActualThemeChanged += (_, _) => ApplyTheme();

        RebuildRows();
        ApplyTheme();
    }

    /// <summary>Rebuilds the visible rows after <see cref="MenuModel.Add"/> or external model updates.</summary>
    public void RefreshRows()
    {
        RebuildRows();
        ApplyTheme();
        SyncHighlight(scrollIntoView: _model.IsByKey);
        PreferredSizeChanged?.Invoke(this, EventArgs.Empty);
    }

    /// <summary>Synchronizes the <see cref="GlideArea"/> highlight and scroll position to <see cref="MenuModel.Highlighted"/>.</summary>
    public void SyncHighlight(bool scrollIntoView = true)
    {
        _restingCursor = _model.IsByKey ? DeskPanelWindow.GetCursorPositionDip() : null;

        if (_model.Highlighted is not { } id || !_rowElements.TryGetValue(id, out FrameworkElement? element))
        {
            _glideArea.Leave();
            return;
        }

        _glideArea.MoveTo(element, animate: !_model.IsByKey);

        if (scrollIntoView && _model.IsByKey)
        {
            object targetId = _model.Beyond ?? id;
            if (_rowElements.TryGetValue(targetId, out FrameworkElement? scrollTarget))
            {
                ScrollElementIntoView(scrollTarget, center: false);
            }
        }
    }

    /// <summary>Focuses the search field if present.</summary>
    public void FocusSearchField()
    {
        _searchBox?.Focus(FocusState.Programmatic);
    }

    /// <summary>
    /// Computes the menu's desired DIP size clamped to width [180..340] (or [280..340] when Looking != null)
    /// and height bounded by <see cref="MenuRoom.Most"/>. Locks width on first measurement.
    /// </summary>
    public SizeF MeasureWantedSize()
    {
        double least = _model.KeepsRoom ? Math.Max(_leastWidth, RoomyWidth) : _leastWidth;
        double most = Math.Max(least, MostWidth);

        if (_lockedWidth <= 0)
        {
            _rowsPanel.Measure(new Size(most - Edge * 2, double.PositiveInfinity));
            double desiredW = Math.Ceiling(_rowsPanel.DesiredSize.Width + Edge * 2);
            _lockedWidth = Math.Clamp(desiredW, least, most);
            Width = _lockedWidth;
        }

        double contentW = Math.Max(1.0, _lockedWidth - Edge * 2);
        _rowsPanel.Measure(new Size(contentW, double.PositiveInfinity));
        _measuredRowsHeight = Math.Ceiling(_rowsPanel.DesiredSize.Height + Edge * 2);

        double headerH = _model.Prompt is not null ? SearchHeight + 1.0 : 0.0;
        double availableForRows = Math.Max(0, _room.Most - headerH);
        double scrollH = _model.KeepsRoom && double.IsFinite(availableForRows)
            ? availableForRows
            : Math.Min(_measuredRowsHeight, availableForRows);

        _scrollContainer.Height = scrollH;
        // Include 2px for the DeskPanelWindow raised ground border
        return new SizeF(_lockedWidth + 2.0, Math.Ceiling(headerH + scrollH + 2.0));
    }

    /// <summary>Updates row bounds in MenuList-local Y-down coordinates for press-drag-release hit testing.</summary>
    public void UpdateRowFrames()
    {
        _model.Frames.Clear();
        if (!IsLoaded) return;

        foreach (var (id, element) in _rowElements)
        {
            if (element.ActualWidth <= 0 || element.ActualHeight <= 0) continue;
            try
            {
                GeneralTransform transform = element.TransformToVisual(this);
                Point origin = transform.TransformPoint(new Point(0, 0));
                _model.Frames[id] = new RectF(origin.X, origin.Y, element.ActualWidth, element.ActualHeight);
            }
            catch
            {
                // Visual not yet attached.
            }
        }
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        ApplyTheme();
        UpdateScrollHeight();
        UpdateRowFrames();
        UpdateScrollFades();
        SyncHighlight(scrollIntoView: _model.IsByKey);

        if (!_hasScrolledInitial && _model.Start is { } startId &&
            _rowElements.TryGetValue(startId, out FrameworkElement? startEl))
        {
            _hasScrolledInitial = true;
            DispatcherQueue?.TryEnqueue(() =>
            {
                ScrollElementIntoView(startEl, center: true);
                UpdateRowFrames();
                UpdateScrollFades();
            });
        }

        if (_model.Prompt is not null)
        {
            FocusSearchField();
        }
    }

    private void OnSearchTextChanged(object sender, TextChangedEventArgs e)
    {
        if (_searchBox is null) return;
        _model.Query = _searchBox.Text;
        RebuildRows();
        ApplyTheme();
        UpdateScrollHeight();
        SyncHighlight(scrollIntoView: true);
        PreferredSizeChanged?.Invoke(this, EventArgs.Empty);
    }

    private void OnGlideAreaPointerExited(object sender, PointerRoutedEventArgs e)
    {
        if (!_model.IsByKey)
        {
            _model.Point(null);
            _glideArea.Leave();
        }
    }

    private void RebuildRows()
    {
        _rowsPanel.Children.Clear();
        _rowElements.Clear();
        _groupDividers.Clear();
        _groupCaptions.Clear();
        _statusLines.Clear();

        List<MenuGroup> groups = _model.Shown;
        bool hasAnyRow = groups.Any(g => g.Rows.Count > 0);

        for (int i = 0; i < groups.Count; i++)
        {
            MenuGroup group = groups[i];
            if (group.Rows.Count == 0) continue;

            if (_rowsPanel.Children.Count > 0)
            {
                Border divider = CreateHairline(new Thickness(4, 5, 4, 5));
                _groupDividers.Add(divider);
                _rowsPanel.Children.Add(divider);
            }

            if (!string.IsNullOrEmpty(group.Title))
            {
                var caption = new TextBlock
                {
                    Text = group.Title,
                    FontFamily = ArcFonts.UiMedium,
                    FontWeight = FontWeights.Medium,
                    FontSize = ArcFonts.Size(ArcTextStyle.Caption),
                    Margin = new Thickness(9, 5, 9, 3),
                    IsHitTestVisible = false,
                };
                _groupCaptions.Add(caption);
                _rowsPanel.Children.Add(caption);
            }

            foreach (MenuRow row in group.Rows)
            {
                FrameworkElement rowView = BuildRowView(row);
                _rowElements[row.Id] = rowView;
                _rowsPanel.Children.Add(rowView);
            }
        }

        if (_model.Looking is { } looking)
        {
            if (hasAnyRow)
            {
                Border divider = CreateHairline(new Thickness(4, 5, 4, 5));
                _groupDividers.Add(divider);
                _rowsPanel.Children.Add(divider);
            }
            _rowsPanel.Children.Add(BuildStatusLine(looking));
        }
        else if (!hasAnyRow)
        {
            _rowsPanel.Children.Add(BuildStatusLine("Nothing with this name"));
        }

        DispatcherQueue?.TryEnqueue(() =>
        {
            UpdateRowFrames();
            UpdateScrollFades();
        });
    }

    private FrameworkElement BuildRowView(MenuRow row)
    {
        ElementTheme theme = ActualTheme;
        bool hasNote = !string.IsNullOrEmpty(row.Note);

        var grid = new Grid
        {
            MinHeight = RowMinHeight,
            Padding = new Thickness(9, hasNote ? 6 : 0, 9, hasNote ? 6 : 0),
            ColumnSpacing = 10,
            Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
            Opacity = row.IsOn ? 1.0 : 0.4,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            Tag = row,
        };

        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto }); // icon / app
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) }); // title + note
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto }); // trailing check + keys

        int colIndex = 0;

        if (!string.IsNullOrEmpty(row.Icon) || !string.IsNullOrEmpty(row.App))
        {
            var leadingPanel = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Spacing = 8,
                VerticalAlignment = hasNote ? VerticalAlignment.Top : VerticalAlignment.Center,
                Margin = hasNote ? new Thickness(0, 2, 0, 0) : new Thickness(0),
                IsHitTestVisible = false,
            };

            if (!string.IsNullOrEmpty(row.Icon))
            {
                var icon = new LegatoIcon(row.Icon, 16)
                {
                    Foreground = MapTone(row.Tone).ColorBrush(theme),
                    Tag = row.Tone,
                };
                leadingPanel.Children.Add(icon);
            }

            if (!string.IsNullOrEmpty(row.App))
            {
                leadingPanel.Children.Add(BuildAppIcon(row.App, theme));
            }

            Grid.SetColumn(leadingPanel, colIndex);
            grid.Children.Add(leadingPanel);
        }

        colIndex = 1;
        var textStack = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 1,
            VerticalAlignment = VerticalAlignment.Center,
            Margin = new Thickness(0, 0, 14, 0),
            IsHitTestVisible = false,
        };

        var titleText = new TextBlock
        {
            Text = row.Title,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Foreground = ArcTheme.ForegroundBrush(theme),
            TextWrapping = TextWrapping.Wrap,
            Tag = "Title",
        };
        textStack.Children.Add(titleText);

        if (hasNote)
        {
            var noteText = new TextBlock
            {
                Text = row.Note,
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(ArcTextStyle.Caption),
                Foreground = ArcTheme.SecondaryBrush(theme),
                TextWrapping = TextWrapping.Wrap,
                Tag = "Note",
            };
            textStack.Children.Add(noteText);
        }

        Grid.SetColumn(textStack, colIndex);
        grid.Children.Add(textStack);

        if (row.IsPicked || !string.IsNullOrEmpty(row.Keys))
        {
            var trailing = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Spacing = 10,
                VerticalAlignment = VerticalAlignment.Center,
                IsHitTestVisible = false,
            };

            if (row.IsPicked)
            {
                trailing.Children.Add(new LegatoIcon("checkmark", 14)
                {
                    Foreground = ArcTheme.ForegroundBrush(theme),
                    Tag = "Checkmark",
                });
            }

            if (!string.IsNullOrEmpty(row.Keys))
            {
                trailing.Children.Add(new QuietKeys(row.Keys)
                {
                    Foreground = ArcTheme.TertiaryBrush(theme),
                    Tag = "Keys",
                });
            }

            Grid.SetColumn(trailing, 2);
            grid.Children.Add(trailing);
        }

        string a11yName = hasNote ? $"{row.Title}, {row.Note}" : row.Title;
        AutomationProperties.SetName(grid, a11yName);
        if (row.IsPicked)
        {
            AutomationProperties.SetHelpText(grid, "Picked");
        }

        grid.PointerEntered += (_, _) => OnRowPointerHover(row);
        grid.PointerMoved += (_, _) => OnRowPointerHover(row);
        grid.PointerPressed += (_, e) =>
        {
            if (!row.IsOn) return;
            var pt = e.GetCurrentPoint(grid);
            if (!pt.Properties.IsLeftButtonPressed) return;
            _model.Point(row.Id);
            SyncHighlight(scrollIntoView: false);
            _glideArea.SetPressed(true);
            e.Handled = true;
        };
        grid.PointerReleased += (_, e) =>
        {
            if (!row.IsOn) return;
            _glideArea.SetPressed(false);
            _pick(row);
            e.Handled = true;
        };
        grid.PointerCanceled += (_, _) => _glideArea.SetPressed(false);
        grid.SizeChanged += (_, _) => UpdateRowFrames();

        return grid;
    }

    private UIElement BuildAppIcon(string appId, ElementTheme theme)
    {
        ImageSource? source = _appIconResolver?.Invoke(appId);
        if (source is not null)
        {
            return new Border
            {
                Width = 20,
                Height = 20,
                CornerRadius = new CornerRadius(4),
                Child = new Image
                {
                    Source = source,
                    Width = 20,
                    Height = 20,
                    Stretch = Stretch.UniformToFill,
                },
            };
        }

        return new Border
        {
            Width = 20,
            Height = 20,
            CornerRadius = new CornerRadius(5),
            Background = ArcTheme.RaisedWellBrush(theme),
            Child = new LegatoIcon("app.dashed", 13)
            {
                Foreground = ArcTheme.SecondaryBrush(theme),
            },
        };
    }

    private UIElement BuildStatusLine(string text)
    {
        var tb = new TextBlock
        {
            Text = text,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Foreground = ArcTheme.SecondaryBrush(ActualTheme),
            VerticalAlignment = VerticalAlignment.Center,
            TextWrapping = TextWrapping.Wrap,
        };
        _statusLines.Add(tb);

        return new Grid
        {
            MinHeight = RowMinHeight,
            Padding = new Thickness(9, 0, 9, 0),
            Children = { tb },
        };
    }

    private void OnRowPointerHover(MenuRow row)
    {
        if (!row.IsOn) return;
        PointF cursor = DeskPanelWindow.GetCursorPositionDip();
        if (_restingCursor is { } resting &&
            Math.Abs(cursor.X - resting.X) < 1.0 &&
            Math.Abs(cursor.Y - resting.Y) < 1.0)
        {
            return;
        }

        _restingCursor = null;
        if (!Equals(_model.Highlighted, row.Id) || _model.IsByKey)
        {
            _model.Point(row.Id);
            SyncHighlight(scrollIntoView: false);
        }
    }

    private void UpdateScrollHeight()
    {
        double headerH = _model.Prompt is not null ? SearchHeight + 1.0 : 0.0;
        double available = Math.Max(0, _room.Most - headerH);
        if (_measuredRowsHeight <= 0 && _lockedWidth > 0)
        {
            _rowsPanel.Measure(new Size(Math.Max(1.0, _lockedWidth - Edge * 2), double.PositiveInfinity));
            _measuredRowsHeight = Math.Ceiling(_rowsPanel.DesiredSize.Height + Edge * 2);
        }

        if (_measuredRowsHeight > 0)
        {
            _scrollContainer.Height = _model.KeepsRoom && double.IsFinite(available)
                ? available
                : Math.Min(_measuredRowsHeight, available);
        }
    }

    private void ScrollElementIntoView(FrameworkElement element, bool center)
    {
        try
        {
            GeneralTransform transform = element.TransformToVisual(_glideArea);
            Point pos = transform.TransformPoint(new Point(0, 0));
            double itemTop = pos.Y + Edge;
            double itemBottom = itemTop + element.ActualHeight;
            double viewTop = _scrollViewer.VerticalOffset;
            double viewHeight = _scrollViewer.ViewportHeight;
            if (viewHeight <= 0) return;

            double targetOffset = viewTop;
            if (center)
            {
                targetOffset = itemTop - (viewHeight - element.ActualHeight) / 2.0;
            }
            else if (itemTop < viewTop + Edge)
            {
                targetOffset = itemTop - Edge;
            }
            else if (itemBottom > viewTop + viewHeight - Edge)
            {
                targetOffset = itemBottom - viewHeight + Edge;
            }
            else
            {
                return;
            }

            targetOffset = Math.Clamp(targetOffset, 0, Math.Max(0, _scrollViewer.ScrollableHeight));
            _scrollViewer.ChangeView(null, targetOffset, null, disableAnimation: ArcMotion.ReduceMotion);
        }
        catch
        {
            // Element not yet measured in visual tree.
        }
    }

    private void UpdateScrollFades()
    {
        bool showTop = _scrollViewer.VerticalOffset > 1.0;
        bool showBottom = _scrollViewer.ScrollableHeight > 1.0 &&
                          _scrollViewer.VerticalOffset < _scrollViewer.ScrollableHeight - 1.0;

        if (showTop != _topFadeVisible)
        {
            _topFadeVisible = showTop;
            ArcMotion.AnimateFade(_topFade, showTop ? 1f : 0f, ArcMotion.Instant);
        }
        if (showBottom != _bottomFadeVisible)
        {
            _bottomFadeVisible = showBottom;
            ArcMotion.AnimateFade(_bottomFade, showBottom ? 1f : 0f, ArcMotion.Instant);
        }
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        SolidColorBrush fg = ArcTheme.ForegroundBrush(theme);
        SolidColorBrush sec = ArcTheme.SecondaryBrush(theme);
        SolidColorBrush tert = ArcTheme.TertiaryBrush(theme);
        SolidColorBrush line = ArcTheme.RaisedLineBrush(theme);

        if (_searchIcon is not null) _searchIcon.Foreground = tert;
        if (_searchBox is not null)
        {
            _searchBox.Foreground = fg;
            _searchBox.PlaceholderForeground = tert;
        }
        if (_searchDivider is not null) _searchDivider.Background = line;

        foreach (Border d in _groupDividers) d.Background = line;
        foreach (TextBlock c in _groupCaptions) c.Foreground = tert;
        foreach (TextBlock s in _statusLines) s.Foreground = sec;

        foreach (FrameworkElement rowEl in _rowElements.Values)
        {
            UpdateRowElementTheme(rowEl, theme, fg, sec, tert);
        }

        Color raised = ArcTheme.Raised(theme);
        Color transparentRaised = Color.FromArgb(0, raised.R, raised.G, raised.B);
        _topFade.Background = new LinearGradientBrush
        {
            StartPoint = new Point(0, 0),
            EndPoint = new Point(0, 1),
            GradientStops =
            {
                new GradientStop { Color = raised, Offset = 0.0 },
                new GradientStop { Color = transparentRaised, Offset = 1.0 },
            },
        };
        _bottomFade.Background = new LinearGradientBrush
        {
            StartPoint = new Point(0, 0),
            EndPoint = new Point(0, 1),
            GradientStops =
            {
                new GradientStop { Color = transparentRaised, Offset = 0.0 },
                new GradientStop { Color = raised, Offset = 1.0 },
            },
        };
    }

    private static void UpdateRowElementTheme(
        DependencyObject root,
        ElementTheme theme,
        SolidColorBrush fg,
        SolidColorBrush sec,
        SolidColorBrush tert)
    {
        int count = VisualTreeHelper.GetChildrenCount(root);
        for (int i = 0; i < count; i++)
        {
            DependencyObject child = VisualTreeHelper.GetChild(root, i);
            if (child is TextBlock tb)
            {
                if (Equals(tb.Tag, "Title")) tb.Foreground = fg;
                else if (Equals(tb.Tag, "Note")) tb.Foreground = sec;
            }
            else if (child is LegatoIcon icon)
            {
                if (icon.Tag is Tone tone) icon.Foreground = MapTone(tone).ColorBrush(theme);
                else if (Equals(icon.Tag, "Checkmark")) icon.Foreground = fg;
            }
            else if (child is QuietKeys qk)
            {
                qk.Foreground = tert;
            }
            else
            {
                UpdateRowElementTheme(child, theme, fg, sec, tert);
            }
        }
    }

    private static Border CreateHairline(Thickness margin = default) => new()
    {
        Height = 1,
        Margin = margin,
        HorizontalAlignment = HorizontalAlignment.Stretch,
        IsHitTestVisible = false,
    };

    internal static ArcTone MapTone(Tone tone) => tone switch
    {
        Tone.Info => ArcTone.Info,
        Tone.Success => ArcTone.Success,
        Tone.Warning => ArcTone.Warning,
        Tone.Danger => ArcTone.Danger,
        Tone.Violet => ArcTone.Violet,
        _ => ArcTone.Neutral,
    };
}
