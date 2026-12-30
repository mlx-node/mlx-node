#nullable enable

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoDesk;
using LegatoWin.AppState;
using LegatoWin.Design;
using LegatoWin.Menu;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;
using Windows.Storage.Streams;

namespace LegatoWin.Settings;

/// <summary>
/// Settings page for managing excluded applications where Legato does not read selections or copied text.
/// Ported 1:1 from LegatoMac/Settings/AppsPage.swift.
/// </summary>
public sealed class AppsPage : UserControl
{
    private readonly DeskModel _app;
    private readonly RowGroup _appsGroup;
    private readonly SelectField _addSelect;
    private readonly SettingRow _addRow;

    private IReadOnlyList<InstalledAppInfo>? _allApps;
    private readonly Dictionary<string, ImageSource> _iconCache = new(StringComparer.OrdinalIgnoreCase);
    private readonly HashSet<string> _iconRequested = new(StringComparer.OrdinalIgnoreCase);
    private readonly Func<string, ImageSource?> _iconResolver;
    private CancellationTokenSource? _loadCts;

    public AppsPage(DeskModel app)
    {
        _app = app;
        _iconResolver = ResolveMenuAppIcon;

        _addSelect = new SelectField
        {
            Title = "Add an app",
            Value = "Add an app",
            SearchPrompt = "Find an app",
            Looking = "Looking for apps…",
            GroupsProvider = BuildAppGroups,
        };
        _addRow = new SettingRow("Your first one", control: _addSelect);

        _appsGroup = new RowGroup
        {
            Note = "A password field is never read, in any app. The text from the screen works everywhere.",
        };

        var body = new SettingsPageBody(
            "Legato reads nothing in these apps: no pill, no shortcut on a selection, and no copied text.");
        body.Add(_appsGroup);

        Content = body;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) => Rebuild();

        Rebuild();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged += OnStateChanged;
        MenuCenter.Shared.AppIconResolver = _iconResolver;
        Rebuild();
        _ = LoadAppsAsync();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged -= OnStateChanged;
        if (ReferenceEquals(MenuCenter.Shared.AppIconResolver, _iconResolver))
        {
            MenuCenter.Shared.AppIconResolver = null;
        }
        _loadCts?.Cancel();
        _loadCts?.Dispose();
        _loadCts = null;
    }

    private void OnStateChanged()
    {
        DispatcherQueue?.TryEnqueue(Rebuild);
    }

    private ImageSource? ResolveMenuAppIcon(string appId) =>
        _iconCache.TryGetValue(appId, out ImageSource? img) ? img : null;

    private async Task LoadAppsAsync()
    {
        _loadCts?.Cancel();
        _loadCts?.Dispose();
        var cts = new CancellationTokenSource();
        _loadCts = cts;

        try
        {
            IReadOnlyList<InstalledAppInfo> apps = await _app.Desk.AppList.GetAllAppsAsync(cts.Token);
            if (cts.IsCancellationRequested) return;
            _allApps = apps;

            DispatcherQueue?.TryEnqueue(() =>
            {
                _addSelect.Looking = null;
                Rebuild();
            });

            // Warm icon cache for running and excluded apps in the background
            HashSet<string> excludedIds = _app.Settings.Desk.ExcludedApps
                .Select(a => a.Id)
                .ToHashSet(StringComparer.OrdinalIgnoreCase);

            foreach (InstalledAppInfo info in apps.Where(a => a.IsRunning || excludedIds.Contains(a.Id)))
            {
                if (cts.IsCancellationRequested) return;
                await EnsureIconCachedAsync(info, cts.Token);
            }
        }
        catch (OperationCanceledException)
        {
        }
        catch
        {
            DispatcherQueue?.TryEnqueue(() => _addSelect.Looking = null);
        }
    }

    private async Task EnsureIconCachedAsync(InstalledAppInfo info, CancellationToken ct)
    {
        if (!_iconRequested.Add(info.Id)) return;
        try
        {
            byte[]? png = info.IconPng;
            if (png is null && !string.IsNullOrWhiteSpace(info.ExecutablePath))
            {
                AppIcon? extracted = await _app.Desk.AppList.ExtractIconAsync(info.ExecutablePath, 32, ct);
                png = extracted?.PngBytes;
            }
            if (png is null || png.Length == 0 || ct.IsCancellationRequested) return;

            byte[] capturedPng = png;
            string appId = info.Id;
            DispatcherQueue?.TryEnqueue(async () =>
            {
                try
                {
                    using var stream = new InMemoryRandomAccessStream();
                    using (var writer = new DataWriter(stream.GetOutputStreamAt(0)))
                    {
                        writer.WriteBytes(capturedPng);
                        await writer.StoreAsync();
                    }
                    stream.Seek(0);
                    var bmp = new BitmapImage();
                    await bmp.SetSourceAsync(stream);
                    _iconCache[appId] = bmp;
                    if (_app.Settings.Desk.ExcludedApps.Any(a => a.Id.Equals(appId, StringComparison.OrdinalIgnoreCase)))
                    {
                        Rebuild();
                    }
                }
                catch
                {
                    // Ignore icon decode failures
                }
            });
        }
        catch
        {
            // Ignore extraction errors
        }
    }

    private void Rebuild()
    {
        _appsGroup.ClearRows();
        IReadOnlyList<ExcludedApp> excluded = _app.Settings.Desk.ExcludedApps;
        ElementTheme theme = ActualTheme;

        if (excluded.Count == 0)
        {
            var empty = new TextBlock
            {
                Text = "No app yet",
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(ArcTextStyle.Callout),
                Foreground = ArcTheme.SecondaryBrush(theme),
                Margin = new Thickness(14, 11, 14, 11),
            };
            _appsGroup.AddRow(empty);
        }
        else
        {
            foreach (ExcludedApp item in excluded)
            {
                ExcludedApp captured = item;
                _appsGroup.AddRow(BuildExcludedRow(captured, theme));
            }
        }

        _addRow.Title = excluded.Count == 0 ? "Your first one" : "Another app";
        _appsGroup.AddRow(_addRow);
    }

    private UIElement BuildExcludedRow(ExcludedApp item, ElementTheme theme)
    {
        UIElement iconEl;
        if (_iconCache.TryGetValue(item.Id, out ImageSource? img))
        {
            iconEl = new Border
            {
                Width = 24,
                Height = 24,
                CornerRadius = new CornerRadius(5),
                Child = new Image
                {
                    Source = img,
                    Width = 24,
                    Height = 24,
                    Stretch = Stretch.UniformToFill,
                },
            };
        }
        else
        {
            iconEl = new Border
            {
                Width = 24,
                Height = 24,
                CornerRadius = new CornerRadius(6),
                Background = ArcTheme.MutedBrush(theme),
                Child = new LegatoIcon("app.dashed", 14) { Foreground = ArcTheme.SecondaryBrush(theme) },
            };
        }

        var nameText = new TextBlock
        {
            Text = item.Name,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Foreground = ArcTheme.ForegroundBrush(theme),
            VerticalAlignment = VerticalAlignment.Center,
            TextTrimming = TextTrimming.CharacterEllipsis,
        };

        var removeBtn = ArcUi.CreateButton("Remove", ArcButtonKind.Plain, () => RemoveApp(item.Id));
        AutomationProperties.SetName(removeBtn, $"Remove {item.Name}");

        var grid = new Grid
        {
            MinHeight = 42,
            Padding = new Thickness(14, 8, 8, 8),
            ColumnSpacing = 12,
        };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        if (iconEl is FrameworkElement iconFe) Grid.SetColumn(iconFe, 0);
        Grid.SetColumn(nameText, 1);
        Grid.SetColumn(removeBtn, 2);
        grid.Children.Add(iconEl);
        grid.Children.Add(nameText);
        grid.Children.Add(removeBtn);
        return grid;
    }

    private IReadOnlyList<MenuGroup> BuildAppGroups()
    {
        HashSet<string> excludedIds = _app.Settings.Desk.ExcludedApps
            .Select(a => a.Id)
            .ToHashSet(StringComparer.OrdinalIgnoreCase);

        IReadOnlyList<InstalledAppInfo> available = (_allApps ?? [])
            .Where(a => !excludedIds.Contains(a.Id))
            .ToList();

        var openNow = available
            .Where(a => a.IsRunning)
            .OrderBy(a => a.Name, StringComparer.CurrentCultureIgnoreCase)
            .Select(BuildAppRow);

        var onThisPc = available
            .Where(a => !a.IsRunning)
            .OrderBy(a => a.Name, StringComparer.CurrentCultureIgnoreCase)
            .Select(BuildAppRow);

        return
        [
            new MenuGroup("Open now", openNow),
            new MenuGroup("On this PC", onThisPc),
        ];
    }

    private MenuRow BuildAppRow(InstalledAppInfo info) =>
        new(info.Id, info.Name, () => AddApp(new ExcludedApp(info.Id, info.Name)))
        {
            App = info.Id,
        };

    private void AddApp(ExcludedApp added)
    {
        _app.Store.Update(s =>
        {
            if (s.Desk.ExcludedApps.Any(a => a.Id.Equals(added.Id, StringComparison.OrdinalIgnoreCase)))
                return s;
            var next = s.Desk.ExcludedApps
                .Append(added)
                .OrderBy(a => a.Name, StringComparer.CurrentCultureIgnoreCase)
                .ToList();
            return s with { Desk = s.Desk with { ExcludedApps = next } };
        });
    }

    private void RemoveApp(string id)
    {
        _app.Store.Update(s => s with
        {
            Desk = s.Desk with
            {
                ExcludedApps = s.Desk.ExcludedApps
                    .Where(a => !a.Id.Equals(id, StringComparison.OrdinalIgnoreCase))
                    .ToList(),
            },
        });
    }
}
