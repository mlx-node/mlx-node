#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.AppState;
using LegatoWin.Design;
using LegatoWin.Menu;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Windows.System;

namespace LegatoWin.Settings;

/// <summary>
/// Settings page for Words to keep, Write it this way replacements, Your rules, Check level, and English variant.
/// Ported 1:1 from LegatoMac/Settings/WordsPage.swift.
/// </summary>
public sealed class WordsPage : UserControl
{
    private static readonly string[] ExampleRules =
    [
        "Write the numbers up to ten as words.",
        "Say “you”, and never “one”.",
    ];

    private readonly DeskModel _app;

    // Words to keep
    private readonly TextBox _keepInput;
    private readonly Button _keepAddBtn;
    private readonly FlowPanel _keepChips;
    private readonly TextBlock _keepNote;

    // Write it this way
    private readonly RowGroup _replaceGroup;
    private readonly TextBox _fromInput;
    private readonly TextBox _toInput;
    private readonly Button _replaceAddBtn;
    private readonly Grid _replaceAddRow;

    // Your rules
    private readonly TextArea _rulesArea;
    private readonly FlowPanel _exampleChips;

    // Check level & English variant
    private readonly ArcSegments _levelSegments;
    private readonly SettingRow _levelRow;
    private readonly SelectField _englishSelect;

    private bool _suppressSync;

    public WordsPage(DeskModel app)
    {
        _app = app;

        // --- 1. Words to keep ---
        _keepInput = FieldBox.CreatePlainTextBox("Add a name or a term", "Word");
        _keepAddBtn = ArcUi.CreateButton("Add", ArcButtonKind.Plain, AddKeepWords);
        _keepAddBtn.IsEnabled = false;

        _keepInput.TextChanged += (_, _) =>
        {
            string text = _keepInput.Text;
            if (text.Contains('\n') || text.Contains('\r'))
            {
                AddKeepWords();
                return;
            }
            _keepAddBtn.IsEnabled = !string.IsNullOrWhiteSpace(text);
        };
        _keepInput.KeyDown += (_, e) =>
        {
            if (e.Key == VirtualKey.Enter)
            {
                e.Handled = true;
                AddKeepWords();
            }
        };

        var keepField = new FieldBox(_keepInput, _keepAddBtn);
        _keepChips = new FlowPanel { HorizontalSpacing = 6, VerticalSpacing = 6 };
        _keepNote = new TextBlock
        {
            Text = "Names and terms that no check marks and no action changes. A pasted list has one word on each line.",
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            TextWrapping = TextWrapping.Wrap,
            Margin = new Thickness(4, 0, 4, 0),
        };

        var keepSection = new StackPanel { Spacing = 10 };
        keepSection.Children.Add(ArcUi.CreateGroupLabel("Words to keep"));
        keepSection.Children.Add(keepField);
        keepSection.Children.Add(_keepChips);
        keepSection.Children.Add(_keepNote);

        // --- 2. Write it this way ---
        _fromInput = FieldBox.CreatePlainTextBox("You write", "What you write");
        _toInput = FieldBox.CreatePlainTextBox("It becomes", "What it becomes");
        _replaceAddBtn = ArcUi.CreateButton("Add", ArcButtonKind.Plain, AddReplacement);
        _replaceAddBtn.IsEnabled = false;

        _fromInput.TextChanged += (_, _) => SyncReplaceAddEnabled();
        _toInput.TextChanged += (_, _) => SyncReplaceAddEnabled();
        _fromInput.KeyDown += (_, e) =>
        {
            if (e.Key == VirtualKey.Enter)
            {
                e.Handled = true;
                _toInput.Focus(FocusState.Keyboard);
            }
        };
        _toInput.KeyDown += (_, e) =>
        {
            if (e.Key == VirtualKey.Enter)
            {
                e.Handled = true;
                AddReplacement();
            }
        };

        var arrowIcon = new LegatoIcon("arrow.forward", 14) { VerticalAlignment = VerticalAlignment.Center };
        _replaceAddRow = new Grid
        {
            MinHeight = 42,
            Padding = new Thickness(12, 3, 6, 3),
            ColumnSpacing = 10,
        };
        _replaceAddRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        _replaceAddRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        _replaceAddRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        _replaceAddRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        Grid.SetColumn(_fromInput, 0);
        Grid.SetColumn(arrowIcon, 1);
        Grid.SetColumn(_toInput, 2);
        Grid.SetColumn(_replaceAddBtn, 3);
        _replaceAddRow.Children.Add(_fromInput);
        _replaceAddRow.Children.Add(arrowIcon);
        _replaceAddRow.Children.Add(_toInput);
        _replaceAddRow.Children.Add(_replaceAddBtn);

        _replaceGroup = new RowGroup
        {
            Title = "Write it this way",
            Note = "When you write the first one, Check offers the second one.",
        };

        // --- 3. Your rules ---
        _rulesArea = new TextArea(
            label: "Your rules",
            prompt: "One rule on each line, in your own words",
            text: _app.Settings.Rules);
        _rulesArea.TextChanged += (_, text) =>
        {
            if (_suppressSync) return;
            _app.Store.Update(s => s with { Rules = text });
            RebuildExampleChips();
        };

        _exampleChips = new FlowPanel { HorizontalSpacing = 6, VerticalSpacing = 6 };

        var rulesSection = new StackPanel { Spacing = 8 };
        rulesSection.Children.Add(ArcUi.CreateGroupLabel("Your rules"));
        rulesSection.Children.Add(_rulesArea);
        rulesSection.Children.Add(_exampleChips);

        // --- 4. Check ---
        _levelSegments = new ArcSegments();
        _levelSegments.SetItems(
            ("standard", CheckLevel.Standard.DisplayName()),
            ("thorough", CheckLevel.Thorough.DisplayName()));
        _levelSegments.SelectionChanged += (_, item) =>
        {
            if (_suppressSync) return;
            CheckLevel level = item.Id == "thorough" ? CheckLevel.Thorough : CheckLevel.Standard;
            _app.Store.Update(s => s with { Level = level });
        };

        _levelRow = new SettingRow("Check level", control: _levelSegments);

        _englishSelect = new SelectField
        {
            Title = "English",
            GroupsProvider = BuildEnglishGroups,
        };

        var checkGroup = new RowGroup { Title = "Check" };
        checkGroup.AddRow(_levelRow);
        checkGroup.AddRow(new SettingRow("English", control: _englishSelect));

        var body = new SettingsPageBody("They count for every action, with every model.");
        body.Add(keepSection);
        body.Add(_replaceGroup);
        body.Add(rulesSection);
        body.Add(checkGroup);

        Content = body;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) =>
        {
            ApplyTheme(arrowIcon);
            SyncFromSettings();
        };

        ApplyTheme(arrowIcon);
        SyncFromSettings();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged += OnStateChanged;
        SyncFromSettings();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged -= OnStateChanged;
    }

    private void OnStateChanged()
    {
        DispatcherQueue?.TryEnqueue(SyncFromSettings);
    }

    private void ApplyTheme(LegatoIcon arrowIcon)
    {
        ElementTheme theme = ActualTheme;
        _keepNote.Foreground = ArcTheme.SecondaryBrush(theme);
        arrowIcon.Foreground = ArcTheme.TertiaryBrush(theme);
    }

    private void AddKeepWords()
    {
        List<string> added = WordEdits.NewWords(_keepInput.Text, _app.Settings.Words.Keep);
        if (added.Count > 0)
        {
            _app.Store.Update(s => s with
            {
                Words = s.Words with { Keep = [.. added, .. s.Words.Keep] },
            });
        }
        _keepInput.Text = string.Empty;
        _keepAddBtn.IsEnabled = false;
        _keepInput.Focus(FocusState.Programmatic);
    }

    private void AddReplacement()
    {
        List<WordReplacement>? updated = WordEdits.Adding(_fromInput.Text, _toInput.Text, _app.Settings.Words.Replacements);
        if (updated is null) return;

        _app.Store.Update(s => s with
        {
            Words = s.Words with { Replacements = updated },
        });
        _fromInput.Text = string.Empty;
        _toInput.Text = string.Empty;
        _replaceAddBtn.IsEnabled = false;
        _fromInput.Focus(FocusState.Programmatic);
    }

    private void SyncReplaceAddEnabled()
    {
        _replaceAddBtn.IsEnabled = WordEdits.Adding(_fromInput.Text, _toInput.Text, _app.Settings.Words.Replacements) is not null;
    }

    private void SyncFromSettings()
    {
        WritingSettings settings = _app.Settings;
        _suppressSync = true;
        try
        {
            if (_rulesArea.Text != settings.Rules)
            {
                _rulesArea.Text = settings.Rules;
            }
            _levelSegments.SelectedId = settings.Level == CheckLevel.Thorough ? "thorough" : "standard";
            _levelRow.Detail = settings.Level == CheckLevel.Standard
                ? "Mistakes only."
                : "Mistakes, and a clearer wording where a sentence is hard to follow.";
            _englishSelect.Value = settings.English.DisplayName();
        }
        finally
        {
            _suppressSync = false;
        }

        RebuildKeepChips();
        RebuildReplaceRows();
        RebuildExampleChips();
        SyncReplaceAddEnabled();
    }

    private void RebuildKeepChips()
    {
        _keepChips.Children.Clear();
        IReadOnlyList<string> words = _app.Settings.Words.Keep;
        _keepChips.Visibility = words.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
        ElementTheme theme = ActualTheme;

        foreach (string word in words)
        {
            string captured = word;
            var label = new TextBlock
            {
                Text = captured,
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(ArcTextStyle.Callout),
                Foreground = ArcTheme.ForegroundBrush(theme),
                Margin = new Thickness(10, 4, 2, 4),
                VerticalAlignment = VerticalAlignment.Center,
            };

            var removeBtn = ArcUi.CreateIconButton($"Remove {captured}", "xmark", 12, () =>
            {
                _app.Store.Update(s => s with
                {
                    Words = s.Words with { Keep = s.Words.Keep.Where(w => w != captured).ToList() },
                });
            });
            removeBtn.Width = 26;
            removeBtn.Height = ArcTheme.Reach;
            removeBtn.MinWidth = 26;
            removeBtn.MinHeight = ArcTheme.Reach;

            var row = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Spacing = 2,
                VerticalAlignment = VerticalAlignment.Center,
            };
            row.Children.Add(label);
            row.Children.Add(removeBtn);

            _keepChips.Children.Add(ArcUi.CreateCard(row, ArcTheme.WellRadius));
        }
    }

    private void RebuildReplaceRows()
    {
        _replaceGroup.ClearRows();
        _replaceGroup.AddRow(_replaceAddRow);

        ElementTheme theme = ActualTheme;
        foreach (WordReplacement row in _app.Settings.Words.Replacements)
        {
            WordReplacement captured = row;
            var pairPanel = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Spacing = 8,
                VerticalAlignment = VerticalAlignment.Center,
            };
            pairPanel.Children.Add(new TextBlock
            {
                Text = captured.From,
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(ArcTextStyle.Callout),
                Foreground = ArcTheme.SecondaryBrush(theme),
                TextWrapping = TextWrapping.Wrap,
            });
            pairPanel.Children.Add(new LegatoIcon("arrow.forward", 13)
            {
                Foreground = ArcTheme.TertiaryBrush(theme),
                VerticalAlignment = VerticalAlignment.Center,
            });
            pairPanel.Children.Add(new TextBlock
            {
                Text = captured.To,
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(ArcTextStyle.Callout),
                Foreground = ArcTheme.ForegroundBrush(theme),
                TextWrapping = TextWrapping.Wrap,
            });

            var removeBtn = ArcUi.CreateIconButton($"Remove {captured.From}", "xmark", 14, () =>
            {
                _app.Store.Update(s => s with
                {
                    Words = s.Words with { Replacements = s.Words.Replacements.Where(r => r.Id != captured.Id).ToList() },
                });
            });

            var grid = new Grid
            {
                MinHeight = 38,
                Padding = new Thickness(14, 5, 6, 5),
                ColumnSpacing = 10,
            };
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            Grid.SetColumn(pairPanel, 0);
            Grid.SetColumn(removeBtn, 1);
            grid.Children.Add(pairPanel);
            grid.Children.Add(removeBtn);

            _replaceGroup.AddRow(grid);
        }
    }

    private void RebuildExampleChips()
    {
        _exampleChips.Children.Clear();
        string current = _app.Settings.Rules;
        ElementTheme theme = ActualTheme;

        foreach (string example in ExampleRules)
        {
            if (current.Contains(example, StringComparison.Ordinal)) continue;
            string captured = example;

            var content = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Spacing = 6,
                Padding = new Thickness(10, 4, 10, 4),
                VerticalAlignment = VerticalAlignment.Center,
            };
            content.Children.Add(new LegatoIcon("plus", 13) { Foreground = ArcTheme.TertiaryBrush(theme) });
            content.Children.Add(new TextBlock
            {
                Text = captured,
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
                Foreground = ArcTheme.ForegroundBrush(theme),
                TextWrapping = TextWrapping.Wrap,
            });

            var btn = ArcUi.CreateButton(content, ArcButtonKind.Secondary, () =>
            {
                string trimmed = _app.Settings.Rules.Trim();
                string next = string.IsNullOrEmpty(trimmed) ? captured : $"{trimmed}\n{captured}";
                _app.Store.Update(s => s with { Rules = next });
            });
            btn.MinHeight = ArcTheme.Reach;
            btn.Padding = new Thickness(0);
            btn.CornerRadius = new CornerRadius(ArcTheme.WellRadius);
            AutomationProperties.SetHelpText(btn, "Adds the rule");
            _exampleChips.Children.Add(btn);
        }

        _exampleChips.Visibility = _exampleChips.Children.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
    }

    private IReadOnlyList<MenuGroup> BuildEnglishGroups()
    {
        EnglishVariant current = _app.Settings.English;
        EnglishVariant[] all =
        [
            EnglishVariant.Any,
            EnglishVariant.American,
            EnglishVariant.British,
            EnglishVariant.Canadian,
            EnglishVariant.Australian,
            EnglishVariant.Indian,
        ];

        return
        [
            new MenuGroup(all.Select(v =>
                new MenuRow(v, v.DisplayName(), () => _app.Store.Update(s => s with { English = v }))
                {
                    IsPicked = v == current,
                })),
        ];
    }
}
