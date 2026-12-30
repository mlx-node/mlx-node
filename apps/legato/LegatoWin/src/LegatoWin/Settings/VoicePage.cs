#nullable enable

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoCore.Text;
using LegatoCore.Voice;
using LegatoDesk;
using LegatoWin.AppState;
using LegatoWin.Design;
using LegatoWin.Menu;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;

namespace LegatoWin.Settings;

/// <summary>
/// Settings page for text-to-speech voices: Windows voices vs Natural voices of Google (Gemini),
/// speed selector, per-language Windows voice pickers with live samples, and 30 Gemini voices.
/// Ported 1:1 from LegatoMac/Settings/VoicePage.swift.
/// </summary>
public sealed class VoicePage : UserControl
{
    private static readonly (string Key, string Name)[] AllVoiceLanguages = BuildAllVoiceLanguages();

    private readonly DeskModel _app;
    private readonly ChoiceRow _systemChoice;
    private readonly ChoiceRow _geminiChoice;
    private readonly ArcSegments _speedSegments;
    private readonly StackPanel _detailHost;

    private readonly List<string> _moreLanguages = [];
    private IReadOnlyDictionary<string, SystemVoiceChoice> _systemChoices = new Dictionary<string, SystemVoiceChoice>();
    private CancellationTokenSource? _loadCts;
    private bool _suppressSpeed;

    public VoicePage(DeskModel app)
    {
        _app = app;

        _systemChoice = new ChoiceRow(
            "Windows voices",
            "Free, and nothing leaves this PC.",
            isPicked: _app.Settings.Desk.Voice.Source == VoiceSource.System,
            onPick: () => PickSource(VoiceSource.System));

        _geminiChoice = new ChoiceRow(
            "Natural voices of Google",
            "They sound like a person. Google gets each text that you hear, with your Gemini key.",
            isPicked: _app.Settings.Desk.Voice.Source == VoiceSource.Gemini,
            onPick: () => PickSource(VoiceSource.Gemini));

        _speedSegments = new ArcSegments();
        _speedSegments.SetItems(
            ("slow", "Slow"),
            ("normal", "Normal"),
            ("fast", "Fast"),
            ("faster", "Faster"));
        _speedSegments.SelectionChanged += (_, item) =>
        {
            if (_suppressSpeed) return;
            VoiceSpeed speed = item.Id switch
            {
                "slow" => VoiceSpeed.Slow,
                "fast" => VoiceSpeed.Fast,
                "faster" => VoiceSpeed.Faster,
                _ => VoiceSpeed.Normal,
            };
            _app.Store.Update(s => s with { Desk = s.Desk with { Voice = s.Desk.Voice with { Speed = speed } } });
        };

        var sourceGroup = new RowGroup();
        sourceGroup.AddRow(_systemChoice);
        sourceGroup.AddRow(_geminiChoice);
        sourceGroup.AddRow(new SettingRow("Speed", control: _speedSegments));

        _detailHost = new StackPanel { Spacing = 24 };

        var body = new SettingsPageBody("Legato reads a text or an answer aloud when you click the speaker.");
        body.Add(sourceGroup);
        body.Add(_detailHost);

        Content = body;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;

        SyncTopControls();
        RebuildDetails();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged += OnStateChanged;
        _app.Desk.Voice.Changed += OnVoiceChanged;
        SyncTopControls();
        RebuildDetails();
        _ = LoadSystemVoicesAsync();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged -= OnStateChanged;
        _app.Desk.Voice.Changed -= OnVoiceChanged;
        _app.Desk.Voice.Stop();
        CancelLoad();
    }

    private void OnStateChanged()
    {
        DispatcherQueue?.TryEnqueue(() =>
        {
            SyncTopControls();
            RebuildDetails();
            if (_app.Settings.Desk.Voice.Source == VoiceSource.System)
            {
                _ = LoadSystemVoicesAsync();
            }
        });
    }

    private void OnVoiceChanged(VoiceEvent ev)
    {
        DispatcherQueue?.TryEnqueue(RebuildDetails);
    }

    private void PickSource(VoiceSource source)
    {
        _app.Desk.Voice.Stop();
        _app.Store.Update(s => s with { Desk = s.Desk with { Voice = s.Desk.Voice with { Source = source } } });
    }

    private void SyncTopControls()
    {
        VoiceSettings voice = _app.Settings.Desk.Voice;
        _systemChoice.IsPicked = voice.Source == VoiceSource.System;
        _geminiChoice.IsPicked = voice.Source == VoiceSource.Gemini;

        _suppressSpeed = true;
        _speedSegments.SelectedId = voice.Speed switch
        {
            VoiceSpeed.Slow => "slow",
            VoiceSpeed.Fast => "fast",
            VoiceSpeed.Faster => "faster",
            _ => "normal",
        };
        _suppressSpeed = false;
    }

    private List<string> ActiveLanguages()
    {
        WritingSettings s = _app.Settings;
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var result = new List<string>();

        IEnumerable<string> candidates = new[] { s.TranslateTo, s.TranslateBack, s.ExplainIn }
            .Where(t => !string.IsNullOrWhiteSpace(t))
            .Select(t => t!)
            .Concat(Languages.DeviceLanguages.Take(3))
            .Concat(s.Desk.RecentLanguages)
            .Concat(s.Desk.Voice.SystemVoices.Keys.OrderBy(k => k, StringComparer.OrdinalIgnoreCase))
            .Concat(_moreLanguages);

        foreach (string tag in candidates)
        {
            string key = Languages.Base(tag);
            if (!string.IsNullOrWhiteSpace(key) && seen.Add(key))
            {
                result.Add(key);
            }
        }

        if (result.Count == 0)
        {
            result.Add("en");
        }
        return result;
    }

    private async Task LoadSystemVoicesAsync()
    {
        CancelLoad();
        var cts = new CancellationTokenSource();
        _loadCts = cts;

        try
        {
            List<string> langs = ActiveLanguages();
            IReadOnlyDictionary<string, SystemVoiceChoice> found =
                await _app.Desk.Voice.GetVoiceChoicesAsync(langs, cts.Token);
            if (cts.IsCancellationRequested) return;
            _systemChoices = found;
            DispatcherQueue?.TryEnqueue(RebuildDetails);
        }
        catch (OperationCanceledException)
        {
        }
        catch
        {
            // Keep existing map
        }
    }

    private void CancelLoad()
    {
        if (_loadCts is not null)
        {
            _loadCts.Cancel();
            _loadCts.Dispose();
            _loadCts = null;
        }
    }

    private void RebuildDetails()
    {
        _detailHost.Children.Clear();
        if (_app.Settings.Desk.Voice.Source == VoiceSource.Gemini)
        {
            BuildNaturalVoicesSection();
        }
        else
        {
            BuildWindowsVoicesSection();
        }
    }

    private void BuildWindowsVoicesSection()
    {
        List<string> languages = ActiveLanguages();
        IReadOnlyDictionary<string, string> savedVoices = _app.Settings.Desk.Voice.SystemVoices;

        var voicesGroup = new RowGroup { Title = "Voice of each language" };

        foreach (string lang in languages)
        {
            string capturedLang = lang;
            string name = Languages.EnglishName(capturedLang);
            _systemChoices.TryGetValue(capturedLang, out SystemVoiceChoice? choice);
            IReadOnlyList<SystemVoiceInfo> voices = choice?.Voices ?? [];
            savedVoices.TryGetValue(capturedLang, out string? savedId);
            SystemVoiceInfo? picked = voices.FirstOrDefault(v => v.Id == savedId);

            if (voices.Count == 0 && choice is not null)
            {
                voicesGroup.AddRow(new SettingRow(name, "This PC has no Windows voice for it yet."));
                continue;
            }

            string displayValue = picked is not null
                ? FormatSystemVoice(picked)
                : choice?.Standard is { } std ? $"Automatic, {std.Name}" : "Automatic";

            var select = new SelectField
            {
                Title = $"Voice for {name}",
                Value = displayValue,
                SearchPrompt = "Find a voice",
                GroupsProvider = () => BuildSystemVoiceMenu(capturedLang, choice, picked),
            };

            var sampleBtn = BuildSampleButton(name, VoiceSamples.Text(capturedLang), capturedLang, VoiceSource.System, enabled: true);

            var controls = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Spacing = 4,
                VerticalAlignment = VerticalAlignment.Center,
            };
            controls.Children.Add(select);
            controls.Children.Add(sampleBtn);

            voicesGroup.AddRow(new SettingRow(name, control: controls));
        }

        // Add another language row
        var remaining = AllVoiceLanguages.Where(l => !languages.Contains(l.Key, StringComparer.OrdinalIgnoreCase)).ToList();
        if (remaining.Count > 0)
        {
            var addSelect = new SelectField
            {
                Title = "Another language",
                Value = "Add a language",
                SearchPrompt = "Find a language",
                GroupsProvider = () =>
                [
                    new MenuGroup(remaining.Select(item =>
                        MenuRow.Language(item.Key, item.Name, isPicked: false, pick: () =>
                        {
                            _moreLanguages.Add(item.Key);
                            RebuildDetails();
                            _ = LoadSystemVoicesAsync();
                        }))),
                ],
            };
            voicesGroup.AddRow(new SettingRow("Another language", control: addSelect));
        }

        _detailHost.Children.Add(voicesGroup);

        if (BuildVoiceProblem(VoiceSource.System) is { } probLine)
        {
            _detailHost.Children.Add(probLine);
        }

        // More Windows voices card
        var stepsStack = new StackPanel { Spacing = 10, Padding = new Thickness(14) };
        stepsStack.Children.Add(ArcUi.CreateNumberedStep(1, "Open Windows Settings, then Time & language › Speech."));
        stepsStack.Children.Add(ArcUi.CreateNumberedStep(2, "Under Manage voices, click Add voices and choose your languages."));
        stepsStack.Children.Add(ArcUi.CreateNumberedStep(3, "Legato picks up new voices automatically."));

        var openSpeechBtn = ArcUi.CreateButton("Open Speech settings", ArcButtonKind.Secondary, () => ArcUi.OpenUri("ms-settings:speech"));
        openSpeechBtn.HorizontalAlignment = HorizontalAlignment.Left;
        openSpeechBtn.Margin = new Thickness(0, 2, 0, 0);
        stepsStack.Children.Add(openSpeechBtn);

        var betterGroup = new RowGroup
        {
            Title = "More Windows voices for free",
            Note = "Legato takes a natural Windows voice as soon as it is installed, unless you picked another one.",
        };
        betterGroup.AddRow(stepsStack);
        _detailHost.Children.Add(betterGroup);
    }

    private void BuildNaturalVoicesSection()
    {
        bool hasKey = _app.Keys.HasKey(Provider.Gemini);
        bool isAllowed = _app.IsAllowed(Provider.Gemini);

        if (!hasKey)
        {
            _detailHost.Children.Add(new HintCard(
                "The natural voices need a Gemini key.",
                new PageLink("Add a key", SettingsPage.Model, _app)));
        }
        else if (!isAllowed)
        {
            _detailHost.Children.Add(new HintCard(
                "Google may not get your texts yet.",
                ArcUi.CreateButton("Allow", ArcButtonKind.Secondary, async () =>
                {
                    await ConsentDialog.ShowAsync(XamlRoot, _app, Provider.Gemini, () => _app.Desk.Voice.Stop());
                    RebuildDetails();
                })));
        }

        NaturalVoice.Speaker speaker = NaturalVoice.Speakers
            .FirstOrDefault(s => s.Id == _app.Settings.Desk.Voice.GeminiVoice)
            ?? NaturalVoice.Speakers[0];

        string sampleLang = Languages.Base(_app.Settings.TranslateTo ?? Languages.DeviceLanguages.FirstOrDefault() ?? "en");

        var select = new SelectField
        {
            Title = "Voice",
            Value = $"{speaker.Id}, {speaker.Detail.ToLowerInvariant()}",
            SearchPrompt = "Find a voice",
            GroupsProvider = () =>
            [
                new MenuGroup(NaturalVoice.Speakers.Select(v =>
                    new MenuRow(v.Id, v.Id, () =>
                    {
                        _app.Store.Update(s => s with
                        {
                            Desk = s.Desk with { Voice = s.Desk.Voice with { GeminiVoice = v.Id } },
                        });
                    })
                    {
                        Note = v.Detail,
                        IsPicked = v == speaker,
                        Also = v.Detail,
                    })),
            ],
        };

        var sampleBtn = BuildSampleButton(
            speaker.Id,
            VoiceSamples.Text(sampleLang),
            sampleLang,
            VoiceSource.Gemini,
            enabled: hasKey && isAllowed);

        var controls = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 4,
            VerticalAlignment = VerticalAlignment.Center,
        };
        controls.Children.Add(select);
        controls.Children.Add(sampleBtn);

        var group = new RowGroup { Title = "Voice for all languages" };
        group.AddRow(new SettingRow("Voice", "It finds the language of a text by itself.", controls));
        _detailHost.Children.Add(group);

        if (BuildVoiceProblem(VoiceSource.Gemini) is { } probLine)
        {
            _detailHost.Children.Add(probLine);
        }
    }

    private Button BuildSampleButton(string name, string text, string language, VoiceSource source, bool enabled)
    {
        IVoiceController voice = _app.Desk.Voice;
        string id = $"sample-{source.ToString().ToLowerInvariant()}-{language}";
        bool isSpeaking = voice.SpeakingId == id && voice.State != VoiceState.Idle;
        bool isLoading = isSpeaking && voice.State == VoiceState.Loading;

        UIElement content = isLoading
            ? ArcUi.CreateSpinner(14)
            : new LegatoIcon(isSpeaking ? "stop.fill" : "play.fill", 14)
            {
                Foreground = isSpeaking ? ArcTheme.ForegroundBrush(ActualTheme) : ArcTheme.SecondaryBrush(ActualTheme),
            };

        var btn = ArcUi.CreateButton(content, ArcButtonKind.Plain, () =>
        {
            voice.Speak(text, language, id, sourceOverride: source);
        });
        btn.Width = ArcTheme.Reach;
        btn.Height = ArcTheme.Reach;
        btn.MinWidth = ArcTheme.Reach;
        btn.MinHeight = ArcTheme.Reach;
        btn.Padding = new Thickness(0);
        btn.IsEnabled = enabled;
        AutomationProperties.SetName(btn, isSpeaking ? "Stop" : $"Hear {name}");
        ToolTipService.SetToolTip(btn, isSpeaking ? "Stop" : $"Hear {name}");
        return btn;
    }

    private ProblemLine? BuildVoiceProblem(VoiceSource source)
    {
        VoiceProblem? err = _app.Desk.Voice.LastError;
        if (err is null) return null;

        if (err.Kind == VoiceProblemKind.NoVoice && source == VoiceSource.System && err.LanguageTag is { } tag)
        {
            return new ProblemLine
            {
                Text = $"This PC has no voice for {Languages.EnglishName(tag)}. You can add one in Windows Speech settings below.",
                Tone = ArcTone.Warning,
            };
        }

        if (err.Kind == VoiceProblemKind.Model && source == VoiceSource.Gemini && err.WritingProblem is { } wp)
        {
            string msg = wp.Kind == WritingProblemKind.NotSetUp
                ? "The natural voice needs a Gemini key."
                : $"{wp.Title()}. {wp.Advice()}";
            return new ProblemLine { Text = msg, Tone = ArcTone.Warning };
        }

        return null;
    }

    private IReadOnlyList<MenuGroup> BuildSystemVoiceMenu(string lang, SystemVoiceChoice? choice, SystemVoiceInfo? picked)
    {
        var autoRow = new MenuRow(string.Empty, "Automatic", () => SetSystemVoice(lang, null))
        {
            Note = choice?.Standard?.Name,
            IsPicked = picked is null,
        };

        var rows = (choice?.Voices ?? []).Select(v =>
        {
            string? note = FormatVoiceNote(v);
            return new MenuRow(v.Id, v.Name, () => SetSystemVoice(lang, v.Id))
            {
                Note = note,
                IsPicked = v.Id == picked?.Id,
                Also = note ?? string.Empty,
            };
        });

        return [new MenuGroup([autoRow]), new MenuGroup(rows)];
    }

    private void SetSystemVoice(string lang, string? voiceId)
    {
        _app.Store.Update(s =>
        {
            var map = new Dictionary<string, string>(s.Desk.Voice.SystemVoices, StringComparer.OrdinalIgnoreCase);
            if (string.IsNullOrEmpty(voiceId)) map.Remove(lang);
            else map[lang] = voiceId;
            return s with { Desk = s.Desk with { Voice = s.Desk.Voice with { SystemVoices = map } } };
        });
    }

    private static string FormatSystemVoice(SystemVoiceInfo voice)
    {
        string? note = FormatVoiceNote(voice);
        return string.IsNullOrEmpty(note) ? voice.Name : $"{voice.Name}, {note}";
    }

    private static string? FormatVoiceNote(SystemVoiceInfo voice)
    {
        var parts = new List<string>(2);
        string[] tagParts = voice.LanguageTag.Split('-');
        if (tagParts.Length >= 2)
        {
            try
            {
                var region = new RegionInfo(tagParts[^1]);
                parts.Add(region.EnglishName);
            }
            catch
            {
                // Ignore non-region subtags
            }
        }
        if (voice.IsNeural) parts.Add("natural");
        return parts.Count == 0 ? null : string.Join(", ", parts);
    }

    private static (string Key, string Name)[] BuildAllVoiceLanguages()
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var list = new List<(string Key, string Name)>();
        foreach (LanguageChoice choice in LanguageChoices.All)
        {
            string key = Languages.Base(choice.Tag);
            if (seen.Add(key))
            {
                list.Add((key, Languages.EnglishName(key)));
            }
        }
        return list.OrderBy(x => x.Name, StringComparer.Ordinal).ToArray();
    }
}
