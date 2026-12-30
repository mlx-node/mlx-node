#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using LegatoCore.Model;
using LegatoWin.AppState;
using LegatoWin.Design;
using Microsoft.UI.Input;
using Microsoft.UI.Text;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Automation.Peers;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Shapes;
using Windows.System;
using Windows.UI;
using Windows.UI.Core;

namespace LegatoWin.Settings;

/// <summary>
/// Dedicated 860x640 (min 760x480) WinUI 3 Settings window with 200px left sidebar (GlideArea + 3 groups +
/// attention dots + keyboard nav), custom titlebar drag region, animated page host, PortatoWatch lifecycle,
/// and unsaved-draft close/switch confirmation guard.
/// Ported 1:1 from LegatoMac/Settings/SettingsWindow.swift.
/// </summary>
public sealed class SettingsWindow : Window
{
    private readonly DeskModel _app;
    private readonly PortatoWatch _portato;
    private readonly AppWindow _appWindow;
    private readonly CancellationTokenSource _watchCts = new();

    private readonly Grid _root;
    private readonly Border _sidebarChrome;
    private readonly GlideArea _sidebarGlide;
    private readonly StackPanel _sidebarGroups;
    private readonly Border _divider;
    private readonly Border _rightPane;
    private readonly Border _titleDragRegion;

    // Header
    private readonly Button _backButton;
    private readonly TextBlock _headerTitle;
    private readonly ContentPresenter _headerActionHost;
    private readonly Button _saveButton;
    private readonly NewActionMenu _newActionMenu;

    // Page host
    private readonly ContentPresenter _pageHost;

    private readonly Dictionary<SettingsPage, (Button Button, Border Pill, LegatoIcon Icon, Ellipse Dot)> _sidebarRows = new();
    private SettingsPage? _renderedPage;
    private bool _isPromptingDraft;
    private bool _allowClose;

    public bool HasUnsavedDraft => _app.Draft.IsChanged;

    public SettingsWindow(DeskModel app)
    {
        _app = app;
        _portato = app.CreatePortatoWatch();
        Title = "Legato Settings";
        Windows.DeskPanelWindow.RegisterWindow(this);

        // --- Sidebar (200px) ---
        _sidebarGroups = new StackPanel
        {
            Spacing = 14,
            Padding = new Thickness(10, 36, 10, 12),
        };

        _sidebarGlide = new GlideArea
        {
            Radius = ArcTheme.ControlRadius,
            Children = { _sidebarGroups },
        };

        var sidebarScroll = new ScrollViewer
        {
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled,
            Content = _sidebarGlide,
        };

        _sidebarChrome = new Border
        {
            Width = 200,
            Child = sidebarScroll,
        };

        BuildSidebarRows();

        // --- Vertical 1px divider ---
        _divider = new Border
        {
            Width = 1,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch,
        };

        // --- Right Pane Header ---
        _titleDragRegion = new Border
        {
            Height = 32,
            Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Top,
        };

        _backButton = ArcUi.CreateIconButton("Back to the actions", "chevron.backward", 16, () => _app.Draft.Leave());
        _backButton.Visibility = Visibility.Collapsed;
        _backButton.Margin = new Thickness(-8, 0, 0, 0);

        _headerTitle = new TextBlock
        {
            FontFamily = ArcFonts.DisplayMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Title2),
            CharacterSpacing = -20,
            VerticalAlignment = VerticalAlignment.Center,
            TextTrimming = TextTrimming.CharacterEllipsis,
        };
        AutomationProperties.SetHeadingLevel(_headerTitle, AutomationHeadingLevel.Level1);

        _saveButton = ArcUi.CreateButton("Save", ArcButtonKind.Primary, () => _app.Draft.Save(_app));
        _newActionMenu = new NewActionMenu(action => _app.Draft.Begin(action));

        _headerActionHost = new ContentPresenter
        {
            VerticalAlignment = VerticalAlignment.Center,
            HorizontalAlignment = HorizontalAlignment.Right,
        };

        var leftHeader = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
            VerticalAlignment = VerticalAlignment.Center,
        };
        leftHeader.Children.Add(_backButton);
        leftHeader.Children.Add(_headerTitle);

        var headerInner = new Grid
        {
            MinHeight = 34,
            MaxWidth = 640,
            Padding = new Thickness(32, 4, 32, 14),
            ColumnSpacing = 12,
            HorizontalAlignment = HorizontalAlignment.Stretch,
        };
        headerInner.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        headerInner.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(leftHeader, 0);
        Grid.SetColumn(_headerActionHost, 1);
        headerInner.Children.Add(leftHeader);
        headerInner.Children.Add(_headerActionHost);

        // --- Page host ---
        _pageHost = new ContentPresenter
        {
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch,
        };

        var rightGrid = new Grid();
        rightGrid.RowDefinitions.Add(new RowDefinition { Height = new GridLength(32) });
        rightGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        rightGrid.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        Grid.SetRow(_titleDragRegion, 0);
        Grid.SetRow(headerInner, 1);
        Grid.SetRow(_pageHost, 2);
        rightGrid.Children.Add(_titleDragRegion);
        rightGrid.Children.Add(headerInner);
        rightGrid.Children.Add(_pageHost);

        _rightPane = new Border { Child = rightGrid };

        // --- Root split ---
        _root = new Grid();
        _root.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        _root.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        _root.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        Grid.SetColumn(_sidebarChrome, 0);
        Grid.SetColumn(_divider, 1);
        Grid.SetColumn(_rightPane, 2);
        _root.Children.Add(_sidebarChrome);
        _root.Children.Add(_divider);
        _root.Children.Add(_rightPane);

        Content = _root;

        _appWindow = ArcUi.ConfigureWindow(
            this,
            _root,
            _titleDragRegion,
            widthDip: 860,
            heightDip: 640,
            minWidthDip: 760,
            minHeightDip: 480,
            resizable: true,
            maximizable: true,
            minimizable: true);

        _appWindow.Closing += OnAppWindowClosing;
        Closed += OnWindowClosed;

        _root.ActualThemeChanged += (_, _) => ApplyTheme();
        _root.PreviewKeyDown += OnRootPreviewKeyDown;

        _app.StateChanged += OnAppStateChanged;
        _app.Draft.Changed += OnDraftChanged;
        _portato.Changed += OnPortatoChanged;

        _ = _portato.FollowAsync(_watchCts.Token);

        ApplyTheme();
        SyncHeader();
        SyncSidebar();
        RenderPage(_app.SettingsPage, animate: false);
    }

    private void OnWindowClosed(object sender, WindowEventArgs args)
    {
        _watchCts.Cancel();
        _watchCts.Dispose();
        _app.StateChanged -= OnAppStateChanged;
        _app.Draft.Changed -= OnDraftChanged;
        _portato.Changed -= OnPortatoChanged;
    }

    private void OnAppWindowClosing(AppWindow sender, AppWindowClosingEventArgs args)
    {
        if (_allowClose) return;

        if (!_app.Draft.Leave(thenClose: () =>
            {
                _allowClose = true;
                DispatcherQueue?.TryEnqueue(Close);
            }))
        {
            args.Cancel = true;
            _app.SettingsPage = SettingsPage.Actions;
            _ = PromptUnsavedDraftAsync();
        }
    }

    private void OnAppStateChanged()
    {
        DispatcherQueue?.TryEnqueue(() =>
        {
            SyncSidebar();
            SyncHeader();
            if (_renderedPage != _app.SettingsPage)
            {
                RenderPage(_app.SettingsPage, animate: true);
            }
        });
    }

    private void OnDraftChanged()
    {
        DispatcherQueue?.TryEnqueue(() =>
        {
            SyncSidebar();
            SyncHeader();
            if (_app.Draft.Asks && !_isPromptingDraft)
            {
                _ = PromptUnsavedDraftAsync();
            }
        });
    }

    private void OnPortatoChanged()
    {
        DispatcherQueue?.TryEnqueue(SyncSidebar);
    }

    private void OnRootPreviewKeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (_app.IsRecordingShortcut) return;

        bool ctrl = (InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Control) & CoreVirtualKeyStates.Down) == CoreVirtualKeyStates.Down;
        bool alt = (InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Menu) & CoreVirtualKeyStates.Down) == CoreVirtualKeyStates.Down;

        // Ctrl+S saves active action draft
        if (ctrl && e.Key == VirtualKey.S && _app.SettingsPage == SettingsPage.Actions && _app.Draft.Action is { } action)
        {
            if (action.IsWhole && _app.Draft.IsChanged)
            {
                _app.Draft.Save(_app);
            }
            e.Handled = true;
            return;
        }

        // Alt+Left goes back from ActionEditor
        if (alt && e.Key == VirtualKey.Left && _app.SettingsPage == SettingsPage.Actions && _app.Draft.Action is not null)
        {
            _app.Draft.Leave();
            e.Handled = true;
        }
    }

    private async Task PromptUnsavedDraftAsync()
    {
        if (_isPromptingDraft || _app.Draft.Action is not { } action || _root.XamlRoot is null)
            return;

        _isPromptingDraft = true;
        try
        {
            var dialog = new ContentDialog
            {
                XamlRoot = _root.XamlRoot,
                Title = $"Save the changes of “{action.ShownName}”?",
                Content = action.IsWhole
                    ? null
                    : new TextBlock
                    {
                        Text = "It needs a name and an instruction before Legato can save it.",
                        FontFamily = ArcFonts.UiRegular,
                        FontSize = ArcFonts.Size(ArcTextStyle.Callout),
                        TextWrapping = TextWrapping.Wrap,
                    },
                SecondaryButtonText = "Discard",
                CloseButtonText = "Go on writing",
                DefaultButton = action.IsWhole ? ContentDialogButton.Primary : ContentDialogButton.Close,
            };

            if (action.IsWhole)
            {
                dialog.PrimaryButtonText = "Save";
                if (Application.Current?.Resources.TryGetValue("ArcPrimaryButtonStyle", out object? pObj) == true &&
                    pObj is Style pStyle)
                {
                    dialog.PrimaryButtonStyle = pStyle;
                }
            }

            if (Application.Current?.Resources.TryGetValue("ArcDangerButtonStyle", out object? dObj) == true &&
                dObj is Style dStyle)
            {
                dialog.SecondaryButtonStyle = dStyle;
            }
            if (Application.Current?.Resources.TryGetValue("ArcSecondaryButtonStyle", out object? sObj) == true &&
                sObj is Style sStyle)
            {
                dialog.CloseButtonStyle = sStyle;
            }

            ContentDialogResult result = await dialog.ShowAsync();
            switch (result)
            {
                case ContentDialogResult.Primary when action.IsWhole:
                    _app.Draft.Save(_app);
                    break;
                case ContentDialogResult.Secondary:
                    _app.Draft.Discard();
                    break;
                default:
                    _app.Draft.Stay();
                    break;
            }
        }
        catch
        {
            _app.Draft.Stay();
        }
        finally
        {
            _isPromptingDraft = false;
        }
    }

    private void BuildSidebarRows()
    {
        _sidebarGroups.Children.Clear();
        _sidebarRows.Clear();

        foreach (SettingsPage[] group in SettingsPageMeta.Groups)
        {
            var groupStack = new StackPanel { Spacing = 1 };
            foreach (SettingsPage page in group)
            {
                SettingsPage captured = page;

                var icon = new LegatoIcon(captured.Symbol(), 16)
                {
                    VerticalAlignment = VerticalAlignment.Center,
                };

                var label = new TextBlock
                {
                    Text = captured.Title(),
                    FontFamily = ArcFonts.UiRegular,
                    FontSize = ArcFonts.Size(ArcTextStyle.Callout),
                    VerticalAlignment = VerticalAlignment.Center,
                    TextTrimming = TextTrimming.CharacterEllipsis,
                };

                var dot = new Ellipse
                {
                    Width = 6,
                    Height = 6,
                    VerticalAlignment = VerticalAlignment.Center,
                    Visibility = Visibility.Collapsed,
                };

                var rowGrid = new Grid
                {
                    MinHeight = 32,
                    Padding = new Thickness(9, 0, 9, 0),
                    ColumnSpacing = 10,
                };
                rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
                rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
                rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
                Grid.SetColumn(icon, 0);
                Grid.SetColumn(label, 1);
                Grid.SetColumn(dot, 2);
                rowGrid.Children.Add(icon);
                rowGrid.Children.Add(label);
                rowGrid.Children.Add(dot);

                var pill = new Border
                {
                    CornerRadius = new CornerRadius(ArcTheme.ControlRadius),
                    Child = rowGrid,
                };

                var button = ArcUi.CreateButton(pill, ArcButtonKind.Quiet, () => NavigateTo(captured));
                button.HorizontalAlignment = HorizontalAlignment.Stretch;
                button.HorizontalContentAlignment = HorizontalAlignment.Stretch;
                button.CornerRadius = new CornerRadius(ArcTheme.ControlRadius);
                GlideArea.SetTrack(button, true);
                GlideArea.SetSqueeze(button, 1.0);
                AutomationProperties.SetName(button, captured.Title());

                button.KeyDown += (_, e) => OnSidebarKeyDown(captured, e);

                _sidebarRows[captured] = (button, pill, icon, dot);
                groupStack.Children.Add(button);
            }
            _sidebarGroups.Children.Add(groupStack);
        }

        _sidebarGlide.RefreshItems();
    }

    private void OnSidebarKeyDown(SettingsPage current, KeyRoutedEventArgs e)
    {
        SettingsPage[] all = SettingsPageMeta.All;
        int idx = Array.IndexOf(all, current);
        if (idx < 0) return;

        if (e.Key == VirtualKey.Up && idx > 0)
        {
            SettingsPage prev = all[idx - 1];
            NavigateTo(prev);
            _sidebarRows[prev].Button.Focus(FocusState.Keyboard);
            e.Handled = true;
        }
        else if (e.Key == VirtualKey.Down && idx + 1 < all.Length)
        {
            SettingsPage next = all[idx + 1];
            NavigateTo(next);
            _sidebarRows[next].Button.Focus(FocusState.Keyboard);
            e.Handled = true;
        }
    }

    private void NavigateTo(SettingsPage page)
    {
        if (_app.SettingsPage == page) return;
        _app.SettingsPage = page;
    }

    private void SyncSidebar()
    {
        ElementTheme theme = _root.ActualTheme;
        SettingsPage active = _app.SettingsPage;

        foreach (var (page, tuple) in _sidebarRows)
        {
            bool isPicked = page == active;
            tuple.Pill.Background = isPicked
                ? ArcTheme.PickedBrush(theme)
                : new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
            tuple.Icon.Foreground = isPicked
                ? ArcTheme.ForegroundBrush(theme)
                : ArcTheme.SecondaryBrush(theme);

            (string Words, ArcTone Tone)? note = AttentionNote(page);
            if (note is { } n)
            {
                tuple.Dot.Fill = n.Tone.ColorBrush(theme);
                tuple.Dot.Visibility = Visibility.Visible;
                ToolTipService.SetToolTip(tuple.Dot, n.Words);
            }
            else
            {
                tuple.Dot.Visibility = Visibility.Collapsed;
            }
        }
    }

    private (string Words, ArcTone Tone)? AttentionNote(SettingsPage page) => page switch
    {
        SettingsPage.Model when !_app.IsModelReady(_portato) => ("Needs attention", ArcTone.Warning),
        SettingsPage.Shortcuts when _app.ShortcutProblems.Count > 0 => ("A shortcut does not work", ArcTone.Warning),
        SettingsPage.Actions when _app.Draft.IsChanged => ("Not saved yet", ArcTone.Neutral),
        _ => null,
    };

    private void SyncHeader()
    {
        SettingsPage page = _app.SettingsPage;
        WritingAction? editingAction = page == SettingsPage.Actions ? _app.Draft.Action : null;

        if (editingAction is not null)
        {
            _backButton.Visibility = Visibility.Visible;
            _headerTitle.Text = string.IsNullOrWhiteSpace(editingAction.Name) ? "New action" : editingAction.Name;
            _saveButton.IsEnabled = editingAction.IsWhole && _app.Draft.IsChanged;
            _headerActionHost.Content = _saveButton;
        }
        else
        {
            _backButton.Visibility = Visibility.Collapsed;
            _headerTitle.Text = page.Title();
            _headerActionHost.Content = page == SettingsPage.Actions ? _newActionMenu : null;
        }
    }

    private void RenderPage(SettingsPage page, bool animate)
    {
        _renderedPage = page;
        UIElement content = page switch
        {
            SettingsPage.Model => new ModelPage(_app, _portato),
            SettingsPage.Compare => new ComparePage(_app, _portato),
            SettingsPage.Pill => new PillPage(_app),
            SettingsPage.Shortcuts => new ShortcutsPage(_app),
            SettingsPage.Actions => new ActionsPage(_app),
            SettingsPage.Languages => new LanguagesPage(_app),
            SettingsPage.Words => new WordsPage(_app),
            SettingsPage.Voice => new VoicePage(_app),
            SettingsPage.Apps => new AppsPage(_app),
            SettingsPage.Permissions => new PermissionsPage(_app),
            SettingsPage.General => new GeneralPage(_app),
            _ => new ModelPage(_app, _portato),
        };

        _pageHost.Content = content;
        if (animate)
        {
            ArcMotion.AnimateEntrance(content, offsetY: 6, duration: ArcMotion.Fast);
        }
    }

    private void ApplyTheme()
    {
        ElementTheme theme = _root.ActualTheme;
        _sidebarChrome.Background = ArcTheme.MutedBrush(theme);
        _divider.Background = ArcTheme.BorderBrush(theme);
        _rightPane.Background = ArcTheme.BackgroundBrush(theme);
        _headerTitle.Foreground = ArcTheme.ForegroundBrush(theme);
        SyncSidebar();
    }
}
