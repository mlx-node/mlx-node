#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.AppState;
using LegatoWin.Design;
using LegatoWin.Menu;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace LegatoWin.Settings;

/// <summary>
/// Settings page for side-by-side comparison across up to 3 additional models.
/// Ported 1:1 from LegatoMac/Settings/ComparePage.swift.
/// </summary>
public sealed class ComparePage : UserControl
{
    private readonly DeskModel _app;
    private readonly PortatoWatch _portato;

    private readonly SwitchRow _compareSwitch;
    private readonly RowGroup _modelsGroup;
    private readonly StackPanel _missingHost;

    private readonly Dictionary<Provider, IReadOnlyList<ModelInfo>> _modelsByProvider = new();
    private CancellationTokenSource? _loadCts;
    private bool _suppressSwitch;

    public ComparePage(DeskModel app, PortatoWatch portato)
    {
        _app = app;
        _portato = portato;

        _compareSwitch = new SwitchRow(
            "Compare each answer",
            "You can also start a comparison in the panel, for one text.",
            _app.Settings.Desk.Compares,
            isOn =>
            {
                if (_suppressSwitch) return;
                _app.Store.Update(s => s with { Desk = s.Desk with { Compares = isOn } });
            });

        var toggleGroup = new RowGroup();
        toggleGroup.AddRow(_compareSwitch);

        _modelsGroup = new RowGroup { Title = "Models" };
        _missingHost = new StackPanel();

        var body = new SettingsPageBody("Ask up to three more models at once. Each answer has its own Copy and Replace.");
        body.Add(toggleGroup);
        body.Add(_modelsGroup);
        body.Add(_missingHost);

        Content = body;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) => Rebuild();

        Rebuild();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged += OnStateChanged;
        _portato.Changed += OnStateChanged;
        Rebuild();
        _ = LoadModelsAsync();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged -= OnStateChanged;
        _portato.Changed -= OnStateChanged;
        _loadCts?.Cancel();
        _loadCts?.Dispose();
        _loadCts = null;
    }

    private void OnStateChanged()
    {
        DispatcherQueue?.TryEnqueue(() =>
        {
            Rebuild();
            _ = LoadModelsAsync();
        });
    }

    private async Task LoadModelsAsync()
    {
        _loadCts?.Cancel();
        _loadCts?.Dispose();
        var cts = new CancellationTokenSource();
        _loadCts = cts;

        foreach (Provider provider in ProviderExtensions.All)
        {
            if (!provider.NeedsKey() || !_app.Keys.HasKey(provider) || _modelsByProvider.ContainsKey(provider))
                continue;

            try
            {
                IReadOnlyList<ModelInfo> list = await _app.Engine.ModelsOfAsync(provider, cts.Token);
                if (cts.IsCancellationRequested) return;
                _modelsByProvider[provider] = list;
                DispatcherQueue?.TryEnqueue(Rebuild);
            }
            catch
            {
                // Keep provider's default model fallback in the menu
            }
        }
    }

    private void Rebuild()
    {
        _suppressSwitch = true;
        _compareSwitch.IsOn = _app.Settings.Desk.Compares;
        _suppressSwitch = false;

        IReadOnlyList<EnginePick> picks = _app.Settings.Desk.ComparesWith;
        bool isFull = picks.Count >= DeskModel.MostCompared;

        _modelsGroup.ClearRows();
        _modelsGroup.Note = isFull
            ? "Three is the most. Remove one to add another."
            : "Every model gets the text, and each company counts it on your account.";

        // Primary model summary
        AnswerSource? first = _app.Engine.SourceOf(null);
        _modelsGroup.AddRow(new SettingRow(
            first?.Model ?? first?.Provider.DisplayName() ?? "No model yet",
            first is null ? "Pick one on the page Model." : "Answers first",
            new PageLink(first is null ? "Pick a model" : "Change", SettingsPage.Model, _app)));

        // Additional comparison picks
        foreach (EnginePick pick in picks)
        {
            _modelsGroup.AddRow(BuildPickRow(pick));
        }

        // Add another model row
        if (!isFull)
        {
            bool hasKey = ProviderExtensions.All.Any(p => p.NeedsKey() && _app.Keys.HasKey(p));
            var select = new SelectField
            {
                Title = "Add a model",
                Value = "Add a model",
                SearchPrompt = "Find a model",
                GroupsProvider = BuildAddGroups,
                IsEnabled = hasKey || _app.Settings.Provider != Provider.Portato,
            };
            _modelsGroup.AddRow(new SettingRow("Another model", control: select));
        }

        // Missing API keys prompt
        _missingHost.Children.Clear();
        Provider[] missing = ProviderExtensions.All.Where(p => p.NeedsKey() && !_app.Keys.HasKey(p)).ToArray();
        if (missing.Length > 0)
        {
            string names = FormatEnglishList(missing.Select(p => p.DisplayName()).ToArray());
            string detail = $"{names} " + (missing.Length == 1 ? "needs a key of its own." : "each need a key of their own.");
            var group = new RowGroup();
            group.AddRow(new SettingRow("More models", detail, new PageLink("Add a key", SettingsPage.Model, _app)));
            _missingHost.Children.Add(group);
        }
    }

    private UIElement BuildPickRow(EnginePick pick)
    {
        ElementTheme theme = ActualTheme;
        string name = ResolvePickName(pick);
        WritingProblem? problem = _app.ProblemOf(pick, _portato);

        var icon = new LegatoIcon(pick.Provider == Provider.Portato ? "desktopcomputer" : "cloud", 16)
        {
            Foreground = ArcTheme.SecondaryBrush(theme),
            VerticalAlignment = VerticalAlignment.Center,
        };

        var title = new TextBlock
        {
            Text = name,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Foreground = ArcTheme.ForegroundBrush(theme),
            TextWrapping = TextWrapping.Wrap,
        };

        var detail = new TextBlock
        {
            Text = problem is not null ? $"{problem.Title()}. {problem.Advice()}" : pick.Provider.DisplayName(),
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            Foreground = problem is not null ? ArcTheme.WarningBrush(theme) : ArcTheme.SecondaryBrush(theme),
            TextWrapping = TextWrapping.Wrap,
        };

        var words = new StackPanel { Spacing = 2, VerticalAlignment = VerticalAlignment.Center };
        words.Children.Add(title);
        words.Children.Add(detail);

        var removeBtn = ArcUi.CreateIconButton($"Remove {name}", "xmark", 14, () => _app.RemoveCompare(pick));

        var grid = new Grid
        {
            MinHeight = 42,
            Padding = new Thickness(14, 9, 8, 9),
            ColumnSpacing = 12,
        };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        Grid.SetColumn(icon, 0);
        Grid.SetColumn(words, 1);
        Grid.SetColumn(removeBtn, 2);
        grid.Children.Add(icon);
        grid.Children.Add(words);
        grid.Children.Add(removeBtn);
        return grid;
    }

    private IReadOnlyList<MenuGroup> BuildAddGroups()
    {
        var groups = new List<MenuGroup>();

        // 1-computer limit: only offer Portato if primary is not Portato
        if (_app.Settings.Provider != Provider.Portato)
        {
            groups.Add(new MenuGroup(
                "Your own computer",
                [BuildMenuRow(new EnginePick(Provider.Portato), "The model that runs there")]));
        }

        foreach (Provider provider in ProviderExtensions.All.Where(p => p.NeedsKey() && _app.Keys.HasKey(p)))
        {
            if (_modelsByProvider.TryGetValue(provider, out IReadOnlyList<ModelInfo>? list) && list.Count > 0)
            {
                groups.Add(new MenuGroup(
                    provider.DisplayName(),
                    list.Select(m => BuildMenuRow(new EnginePick(provider, m.Id), m.Name, m.Detail))));
            }
            else
            {
                groups.Add(new MenuGroup(
                    provider.DisplayName(),
                    [BuildMenuRow(new EnginePick(provider), "Its default model")]));
            }
        }

        return groups;
    }

    private MenuRow BuildMenuRow(EnginePick pick, string title, string note = "")
    {
        bool canAdd = !_app.IsFirst(pick) && !_app.Settings.Desk.ComparesWith.Contains(pick);
        return new MenuRow(pick.Id, title, () => AddPick(pick))
        {
            Note = string.IsNullOrEmpty(note) ? null : note,
            IsOn = canAdd,
            Also = pick.Provider.DisplayName(),
        };
    }

    private void AddPick(EnginePick pick)
    {
        if (_app.IsAllowed(pick.Provider))
        {
            _app.CompareWith(pick);
        }
        else
        {
            _ = ConsentDialog.ShowAsync(XamlRoot, _app, pick.Provider, () => _app.CompareWith(pick));
        }
    }

    private string ResolvePickName(EnginePick pick)
    {
        if (_modelsByProvider.TryGetValue(pick.Provider, out IReadOnlyList<ModelInfo>? list))
        {
            ModelInfo? found = list.FirstOrDefault(m => m.Id == pick.Model);
            if (found is not null) return found.Name;
        }
        return _app.Engine.SourceOf(pick)?.Model ?? pick.Model ?? pick.Provider.DisplayName();
    }

    private static string FormatEnglishList(string[] items) => items.Length switch
    {
        0 => string.Empty,
        1 => items[0],
        2 => $"{items[0]} and {items[1]}",
        _ => $"{string.Join(", ", items[..^1])}, and {items[^1]}",
    };
}
