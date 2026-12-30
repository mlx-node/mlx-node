#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoCore.Text;
using LegatoWin.AppState;
using LegatoWin.Design;
using LegatoWin.Menu;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace LegatoWin.Settings;

/// <summary>
/// Settings page for translation languages (First language, Turn back, Second language) and explanation language.
/// Ported 1:1 from LegatoMac/Settings/LanguagesPage.swift.
/// </summary>
public sealed class LanguagesPage : UserControl
{
    private readonly DeskModel _app;
    private readonly RowGroup _translateGroup;
    private readonly StackPanel _sameWarningHost;
    private readonly RowGroup _explainGroup;

    public LanguagesPage(DeskModel app)
    {
        _app = app;

        _translateGroup = new RowGroup { Title = "Translate" };
        _sameWarningHost = new StackPanel();
        _explainGroup = new RowGroup { Title = "Explanations" };

        var body = new SettingsPageBody(
            "The panel starts with these languages. For one text, you can pick other ones there.");
        body.Add(_translateGroup);
        body.Add(_sameWarningHost);
        body.Add(_explainGroup);

        Content = body;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;

        Rebuild();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged += OnStateChanged;
        Rebuild();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged -= OnStateChanged;
    }

    private void OnStateChanged()
    {
        DispatcherQueue?.TryEnqueue(Rebuild);
    }

    private void Rebuild()
    {
        WritingSettings settings = _app.Settings;
        string deviceLang = Languages.DeviceLanguages.FirstOrDefault() ?? "en";
        string deviceName = Languages.EnglishName(deviceLang);
        string first = settings.TranslateTo ?? deviceLang;
        string firstName = Languages.EnglishName(first);

        _translateGroup.ClearRows();

        // 1. First language
        _translateGroup.AddRow(BuildLanguageRow(
            title: "First language",
            detail: "Texts are translated into it.",
            noneLabel: $"Language of Windows, {deviceName}",
            picked: settings.TranslateTo,
            onPick: tag => _app.Store.Update(s => s with { TranslateTo = tag })));

        // 2. Turn back switch
        var turnBackSwitch = new SwitchRow(
            "Turn back",
            settings.Desk.TurnsBack
                ? $"A text that is in {firstName} already goes to the second language."
                : $"A text that is in {firstName} already stays in it.",
            settings.Desk.TurnsBack,
            isOn => _app.Store.Update(s => s with { Desk = s.Desk with { TurnsBack = isOn } }));
        _translateGroup.AddRow(turnBackSwitch);

        // 3. Second language (when Turn back is enabled)
        if (settings.Desk.TurnsBack)
        {
            string autoBack = ComputeAutoBack(settings, first);
            _translateGroup.AddRow(BuildLanguageRow(
                title: "Second language",
                detail: null,
                noneLabel: $"Automatic, {Languages.EnglishName(autoBack)}",
                picked: settings.TranslateBack,
                onPick: tag => _app.Store.Update(s => s with { TranslateBack = tag })));
        }

        // Same-language warning HintCard
        _sameWarningHost.Children.Clear();
        if (settings.Desk.TurnsBack &&
            settings.TranslateBack is { } backTag &&
            Languages.IsSame(backTag, first))
        {
            _sameWarningHost.Children.Add(new HintCard(
                "Both languages are the same. Legato picks another second one."));
        }

        // 4. Explain in
        _explainGroup.ClearRows();
        _explainGroup.AddRow(BuildLanguageRow(
            title: "Explain in",
            detail: "Also for Define and for the reasons of Check.",
            noneLabel: $"Language of Windows, {deviceName}",
            picked: settings.ExplainIn,
            onPick: tag => _app.Store.Update(s => s with { ExplainIn = tag })));
    }

    private static string ComputeAutoBack(WritingSettings settings, string first)
    {
        WritingSettings probe = settings with { TranslateBack = null };
        return Languages.Target(string.Empty, from: first, settings: probe, turnsBack: true);
    }

    private static SettingRow BuildLanguageRow(
        string title,
        string? detail,
        string noneLabel,
        string? picked,
        Action<string?> onPick)
    {
        string value = picked is not null ? Languages.EnglishName(picked) : noneLabel;
        var select = new SelectField
        {
            Title = title,
            Value = value,
            SearchPrompt = "Find a language",
            GroupsProvider = () => BuildLanguageGroups(noneLabel, picked, onPick),
        };
        return new SettingRow(title, detail, select);
    }

    private static IReadOnlyList<MenuGroup> BuildLanguageGroups(
        string noneLabel,
        string? picked,
        Action<string?> onPick)
    {
        var noneRow = new MenuRow(string.Empty, noneLabel, () => onPick(null))
        {
            IsPicked = picked is null,
        };

        var langRows = LanguageChoices.All.Select(choice =>
            MenuRow.Language(choice.Tag, choice.Name, isPicked: choice.Tag == picked, pick: () => onPick(choice.Tag)));

        return [new MenuGroup([noneRow]), new MenuGroup(langRows)];
    }
}
