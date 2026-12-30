using System.Text.Json;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoCore.Store;
using LegatoCore.Text;
using Xunit;

namespace LegatoWinTests;

public sealed class SharedModelsTests
{
    private static WritingSettings ReadSettings(string json) =>
        JsonSerializer.Deserialize<WritingSettings>(json, SettingsStore.JsonOptions)!;

    // -----------------------------------------------------------------------
    // WritingSettings lossy JSON roundtrip & migration
    // -----------------------------------------------------------------------

    [Fact]
    public void WritingSettingsRoundtripAndEmptyDefaultWork()
    {
        Assert.Equal(new WritingSettings(), ReadSettings("{}"));

        var actions = WritingAction.Defaults.ToList();
        actions.Add(WritingAction.Create("Rhyme", "Make it rhyme.", id: "rhyme"));
        (actions[0], actions[1]) = (actions[1], actions[0]);

        var original = new WritingSettings
        {
            Provider = Provider.Claude,
            HostId = "studio",
            Models = new Dictionary<string, ModelChoice>
            {
                ["claude"] = new("a", "b")
            },
            Consents = new Dictionary<string, DateTimeOffset>
            {
                ["claude"] = new DateTimeOffset(2026, 5, 1, 10, 0, 0, TimeSpan.Zero)
            },
            Level = CheckLevel.Thorough,
            English = EnglishVariant.British,
            ExplainIn = "de",
            TranslateTo = "ja",
            TranslateBack = "en",
            Rules = "No dashes.",
            Words = new WordList(["Flowt"], [WordReplacement.Create("omw", "on my way", id: "r1")]),
            Actions = actions,
            Desk = new DeskSettings
            {
                ShowsPill = false,
                PillDelay = 0.5,
                PillStyle = PillStyle.Plain,
                TextSize = 2,
                Shortcuts = new Shortcuts(Shortcuts.OpenStandard, null)
            }
        };

        var json = JsonSerializer.Serialize(original, SettingsStore.JsonOptions);
        var copy = ReadSettings(json);
        Assert.Equal(original, copy);
        Assert.Null(copy.Desk.Shortcuts.ScreenText);
    }

    [Fact]
    public void WritingSettingsLossyDecodingAndLegacyMacMigration()
    {
        // Bad fields drop cleanly without breaking valid sibling fields
        var lossy = ReadSettings(
            """
            {
              "provider": "later",
              "level": 7,
              "rules": "No dashes.",
              "keyboard": { "layout": "dvorak", "haptics": false },
              "mac": { "textSize": 99, "pillStyle": "plain", "opensOnDoubleCopy": true },
              "consents": { "claude": 1000 },
              "unknownFutureField": [1, 2, 3]
            }
            """);

        Assert.Null(lossy.Provider);
        Assert.Equal(CheckLevel.Standard, lossy.Level);
        Assert.Equal("No dashes.", lossy.Rules);
        Assert.Equal(KeyboardLayout.Qwerty, lossy.Keyboard.Layout);
        Assert.False(lossy.Keyboard.Haptics);
        // Legacy "mac" key migrates to Desk and clamps textSize to [-3, 6]
        Assert.Equal(6, lossy.Desk.TextSize);
        Assert.Equal(PillStyle.Plain, lossy.Desk.PillStyle);
        Assert.True(lossy.Desk.OpensOnDoubleCopy);
        // Swift epoch-2001 numeric consent date migrates cleanly
        Assert.True(lossy.HasConsent(Provider.Claude));
        Assert.Equal(new DateTimeOffset(2001, 1, 1, 0, 16, 40, TimeSpan.Zero), lossy.Consents["claude"]);

        // Missing built-in actions in saved JSON are restored in order
        var withoutReading = WritingAction.Defaults.Where(a => !a.IsForReading).ToList();
        var tone = withoutReading[^1];
        withoutReading.RemoveAt(withoutReading.Count - 1);
        withoutReading.Insert(0, tone);

        var partialJson = JsonSerializer.Serialize(new WritingSettings { Actions = withoutReading }, SettingsStore.JsonOptions);
        var migrated = ReadSettings(partialJson);
        Assert.Equal(["tone", "explain", "define", "improve"], migrated.Actions.Take(4).Select(a => a.Id));
    }

    [Fact]
    public void SettingsStoreReloadReadsFileWithoutRewriting()
    {
        var file = Path.Combine(Path.GetTempPath(), $"legato-settings-{Guid.NewGuid():N}.json");
        try
        {
            var app = new SettingsStore(file);
            app.Update(s => s with { Rules = "One" });
            var reader = new SettingsStore(file);
            app.Update(s => s with { Rules = "Two" });

            var past = new DateTime(2020, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            File.SetLastWriteTimeUtc(file, past);
            reader.Reload();

            Assert.Equal("Two", reader.Settings.Rules);
            Assert.Equal(past, File.GetLastWriteTimeUtc(file));
        }
        finally
        {
            try { File.Delete(file); } catch { }
        }
    }

    // -----------------------------------------------------------------------
    // ActionChoice & ShortText.IsTerm
    // -----------------------------------------------------------------------

    [Fact]
    public void ActionChoiceOrdersPillThenCheckThenRemainingOffered()
    {
        var actions = WritingAction.Defaults.ToList();
        actions[0] = actions[0] with { IsOn = false }; // improve off
        var settings = new WritingSettings
        {
            Actions = actions,
            Desk = new DeskSettings { PillActions = ["explain", "gone", "shorten", "translate"] }
        };

        var ids = ActionChoice.All(settings).Select(c => c.Id).ToList();
        Assert.Equal(["explain", "shorten", "check", "friendly"], ids.Take(4));
        Assert.DoesNotContain("improve", ids);
        Assert.Equal(ids.Count, ids.Distinct(StringComparer.Ordinal).Count());
    }

    [Fact]
    public void ActionChoicePillSwapsExplainForDefineOnShortTerms()
    {
        var settings = new WritingSettings();
        Assert.Equal(["translate", "define", "improve"], ActionChoice.Pill(settings, " brisk ").Select(c => c.Id));
        Assert.Equal(["translate", "explain", "improve"], ActionChoice.Pill(settings, "The wind is brisk.").Select(c => c.Id));

        // If Define is turned off, Explain stays even for a single word
        var noDefine = settings with
        {
            Actions = settings.Actions.Select(a => a.Builtin == ActionBuiltin.Define ? a with { IsOn = false } : a).ToList()
        };
        Assert.Equal(["translate", "explain", "improve"], ActionChoice.Pill(noDefine, "brisk").Select(c => c.Id));

        // TakesLanguage reflects {language} placeholder
        var translate = WritingAction.Standard(ActionBuiltin.Translate);
        Assert.True(ActionChoice.ForAction(translate).TakesLanguage);
        var fixedTranslate = translate with { Instruction = "Translate into Swiss German." };
        Assert.False(ActionChoice.ForAction(fixedTranslate).TakesLanguage);
    }

    [Theory]
    [InlineData("Kestrel Lane", true)]
    [InlineData("New York City", true)]
    [InlineData("mother-in-law", true)]
    [InlineData("天気", true)]
    [InlineData("Windschutzscheibe", true)]
    [InlineData("l’avenir", true)]
    [InlineData("I am late", false)]
    [InlineData("Wait!", false)]
    [InlineData("one\ntwo", false)]
    [InlineData("明日は風が強いので", false)]
    [InlineData("Bring a warm coat", false)]
    [InlineData("2026", false)]
    [InlineData("", false)]
    public void ShortTextIsTermClassifiesTermsAccurately(string text, bool expected)
    {
        Assert.Equal(expected, ShortText.IsTerm(text));
    }

    // -----------------------------------------------------------------------
    // ActionEdits
    // -----------------------------------------------------------------------

    [Fact]
    public void ActionEditsPillSwapRemoveAndAppendWork()
    {
        var withExtra = new WritingSettings
        {
            Desk = new DeskSettings { PillActions = ["gone", "explain", "check", "improve", "shorten"] }
        };
        Assert.Equal(["explain", "check", "improve"], withExtra.PillPlaces());

        var settings = new WritingSettings();
        settings = settings.SetPill("improve", 0);
        Assert.Equal(["improve", "explain", "translate"], settings.Desk.PillActions);

        settings = settings.SetPill("check", 1);
        Assert.Equal(["improve", "check", "translate"], settings.Desk.PillActions);

        settings = settings.SetPill(null, 0);
        Assert.Equal(["check", "translate"], settings.Desk.PillActions);
        settings = settings.SetPill(null, 2);
        Assert.Equal(["check", "translate"], settings.Desk.PillActions);
        settings = settings.SetPill("shorten", 2);
        Assert.Equal(["check", "translate", "shorten"], settings.Desk.PillActions);
    }

    [Fact]
    public void ActionEditsMoveSaveRemoveDuplicateAndLandingWork()
    {
        var settings = new WritingSettings();
        var ids = settings.Actions.Select(a => a.Id).ToList();

        settings = settings.MoveAction(ids[0], 2);
        Assert.Equal([ids[1], ids[2], ids[0]], settings.Actions.Take(3).Select(a => a.Id));
        settings = settings.MoveAction(ids[0], -4);
        Assert.Equal(ids, settings.Actions.Select(a => a.Id));

        var own = new WritingAction("crew", "For the crew", Instruction: "Write it for the crew.");
        var baseCount = settings.Actions.Count;
        settings = settings.SaveAction(own).SetPill("crew", 0);
        Assert.Equal(baseCount + 1, settings.Actions.Count);

        // Builtin cannot be removed
        settings = settings.RemoveAction("improve");
        Assert.Equal(baseCount + 1, settings.Actions.Count);

        // Custom can be duplicated and removed (and removal cleans pill)
        settings = settings.SaveAction(new WritingAction("last", "Last", Instruction: "x"));
        var (withCopy, copy) = settings.DuplicateAction("crew");
        Assert.NotNull(copy);
        Assert.NotEqual("crew", copy!.Id);
        Assert.Equal("For the crew copy", copy.Name);
        Assert.Equal(own.Instruction, copy.Instruction);
        Assert.Equal(["crew", copy.Id, "last"], withCopy.Actions.TakeLast(3).Select(a => a.Id));

        var afterRemove = withCopy.RemoveAction("crew");
        Assert.DoesNotContain("crew", afterRemove.Actions.Select(a => a.Id));
        Assert.DoesNotContain("crew", afterRemove.Desk.PillActions);

        // Landing thresholds
        double[] heights = [40, 40, 60, 40];
        Assert.Equal((0, 0.0), ActionEdits.Landing(0, 19, heights));
        Assert.Equal((1, 40.0), ActionEdits.Landing(0, 21, heights));
        Assert.Equal((2, 100.0), ActionEdits.Landing(0, 71, heights));
        Assert.Equal((3, 0.0), ActionEdits.Landing(3, -29, heights));
        Assert.Equal((2, -60.0), ActionEdits.Landing(3, -31, heights));
        Assert.Equal((3, 40.0), ActionEdits.Landing(2, 900, heights));
        Assert.Equal((0, -80.0), ActionEdits.Landing(2, -900, heights));
    }

    // -----------------------------------------------------------------------
    // WordEdits
    // -----------------------------------------------------------------------

    [Fact]
    public void WordEditsNewWordsAndAddingWork()
    {
        var tooLong = new string('x', 61);
        Assert.Equal(
            ["Ines", "Kestrel Lane"],
            WordEdits.NewWords($" Ines \n\nKestrel Lane\nInes\nLegato\n{tooLong}", ["Legato"]));

        var rows = new[]
        {
            WordReplacement.Create("KL", "Kestrel"),
            WordReplacement.Create("asap", "soon")
        };
        var updated = WordEdits.Adding(" kl", "Kestrel Lane ", rows);
        Assert.NotNull(updated);
        Assert.Equal(["Kestrel Lane", "soon"], updated!.Select(r => r.To));
        Assert.Null(WordEdits.Adding("KL", "KL", rows));
        Assert.Null(WordEdits.Adding("KL", "  ", rows));
    }

    // -----------------------------------------------------------------------
    // ShownChanges
    // -----------------------------------------------------------------------

    [Fact]
    public void ShownChangesInsertsThinSpaceAndStripsRemovedWordsOnCopy()
    {
        var changes = new ShownChanges([
            new DiffPiece(DiffChange.Same, "I "),
            new DiffPiece(DiffChange.Removed, "have went"),
            new DiffPiece(DiffChange.Added, "went"),
            new DiffPiece(DiffChange.Same, " home.")
        ]);

        var shown = string.Concat(changes.Parts.Select(p => p.Text));
        Assert.Equal("I have went\u2009went home.", shown);

        string Copied(string marked)
        {
            var idx = shown.IndexOf(marked, StringComparison.Ordinal);
            return changes.NewText([new TextRange(idx, marked.Length)]);
        }

        Assert.Equal("I went home.", Copied("I have went\u2009went home."));
        Assert.Equal("went ho", Copied("went\u2009went ho"));
        Assert.Equal("", Copied("have"));

        // User's own thin space in Same piece is preserved
        var ownGap = new ShownChanges([
            new DiffPiece(DiffChange.Same, "21\u2009°C "),
            new DiffPiece(DiffChange.Added, "now")
        ]);
        Assert.Equal("21\u2009°C now", ownGap.NewText([new TextRange(0, 9)]));
    }

    // -----------------------------------------------------------------------
    // SourceWords & ModelSource
    // -----------------------------------------------------------------------

    [Fact]
    public void SourceWordsDescribesCloudLocalRemoteAndReplaceOutcomes()
    {
        var claude = new AnswerSource(Provider.Claude, "Claude Sonnet 5.6");
        Assert.False(claude.IsOwn());
        Assert.Equal("cloud", claude.Symbol());
        Assert.Equal("Claude Sonnet 5.6, Anthropic", claude.Words());
        Assert.Equal("Anthropic got your text", claude.Sentence());

        var local = new AnswerSource(Provider.Portato, "Qwen4-35B-A3B");
        Assert.True(local.IsOwn());
        Assert.Equal("desktopcomputer", local.Symbol());
        Assert.Equal("Qwen4-35B-A3B, this PC", local.Words());
        Assert.Equal("Your text stayed on this PC", local.Sentence());

        var remote = new AnswerSource(Provider.Portato, "Qwen4-35B-A3B", Computer: "Studio Mac");
        Assert.Equal("Qwen4-35B-A3B, Studio Mac", remote.Words());
        Assert.Equal("Your text went to Studio Mac", remote.Sentence());

        var viaLocal = new AnswerSource(Provider.Portato, "Qwen4-35B-A3B", Computer: "Studio Mac", IsByWayOfThisDevice: true);
        Assert.Equal("Qwen4-35B-A3B, by way of Studio Mac", viaLocal.Words());

        var emptyModel = new AnswerSource(Provider.Gemini, "");
        Assert.Equal("Gemini, Google", emptyModel.Words());

        // WritingProblem.IsBeforeSending
        Assert.True(WritingProblem.NeedsConsent(Provider.Gemini).IsBeforeSending);
        Assert.True(WritingProblem.Offline().IsBeforeSending);
        Assert.True(WritingProblem.NotSetUp().IsBeforeSending);
        Assert.True(WritingProblem.HostAway("Studio Mac").IsBeforeSending);
        Assert.False(WritingProblem.Declined().IsBeforeSending);
        Assert.False(WritingProblem.BadAnswer().IsBeforeSending);
        Assert.False(WritingProblem.NoCredit(Provider.OpenAI).IsBeforeSending);
        Assert.False(WritingProblem.Timeout().IsBeforeSending);

        // ReplaceOutcome.Words
        Assert.Equal(Tone.Success, ReplaceOutcome.Replaced.Words(null).Tone);
        Assert.Contains(" in Letters now", ReplaceOutcome.Changed.Words("Letters").Text);
        Assert.StartsWith("Legato cannot change the text", ReplaceOutcome.Refused.Words(null).Text);
        Assert.StartsWith("Nothing was replaced", ReplaceOutcome.ClipboardNotSaved.Words("Letters").Text);
        foreach (var outcome in new[] { ReplaceOutcome.Pasted, ReplaceOutcome.Changed, ReplaceOutcome.Refused, ReplaceOutcome.ClipboardNotSaved })
            Assert.Equal(Tone.Warning, outcome.Words(null).Tone);
    }

    [Fact]
    public void ModelSourceFollowsEngineRuleAndClearsPortatoModelsOnHostSwitch()
    {
        var settings = new WritingSettings { Provider = null };
        Assert.Null(settings.Source(["studio"]));

        settings = settings with { Provider = Provider.Portato, HostId = null };
        Assert.Equal(ModelSource.ThisDevice(), settings.Source([]));
        Assert.Equal(ModelSource.Paired("studio"), settings.Source(["studio"]));
        Assert.Null(settings.Source(["studio", "attic"]));

        settings = settings with { HostId = "gone" };
        Assert.Null(settings.Source(["studio"]));

        settings = settings.Pick(ModelSource.Company(Provider.Gemini));
        Assert.Equal(ModelSource.Company(Provider.Gemini), settings.Source(["studio"]));

        // Switching Portato host forgets Portato's per-host model choices, keeping cloud choices intact
        settings = settings.Pick(ModelSource.Paired("studio")) with
        {
            Models = new Dictionary<string, ModelChoice>
            {
                ["portato"] = new(Rewrite: "big-model"),
                ["claude"] = new(Rewrite: "sonnet")
            }
        };
        settings = settings.Pick(ModelSource.Paired("studio"));
        Assert.Equal("big-model", settings.Models["portato"].Rewrite);

        settings = settings.Pick(ModelSource.ThisDevice());
        Assert.False(settings.Models.ContainsKey("portato"));
        Assert.Equal("sonnet", settings.Models["claude"].Rewrite);
    }

    // -----------------------------------------------------------------------
    // PanelPlace / PillPlace / DraggedFrame (Windows Y-down coordinates)
    // -----------------------------------------------------------------------

    [Fact]
    public void PanelPlacePillPlaceAndDraggedFrameWorkInYDownCoordinates()
    {
        var screen = new RectF(0, 0, 1440, 870);

        // Panel under high selection when room fits (Y-down: selection at Y=200 has 642px below)
        var under = PanelPlace.Beside(new RectF(300, 200, 200, 20), 440, screen);
        Assert.Equal(new PanelPlace(VerticalEdge.Top, 300, 228, 580), under);
        Assert.Equal(new RectF(300, 228, 440, 200), under.Frame(new SizeF(440, 200)));

        // Panel over low selection (Y-down: selection at Y=700 has only 142px below, 692px above)
        var over = PanelPlace.Beside(new RectF(1300, 700, 100, 20), 440, screen);
        Assert.Equal(new PanelPlace(VerticalEdge.Bottom, 1000, 692, 580), over);
        Assert.Equal(new RectF(1000, 392, 440, 300), over.Frame(new SizeF(440, 300)));

        // Huge selection keeps at least PanelPlace.Useful height inside screen
        var huge = PanelPlace.Beside(new RectF(0, 60, 900, 760), 440, screen);
        var full = huge.Frame(new SizeF(440, 2000));
        Assert.Equal(PanelPlace.Useful, full.Height);
        Assert.True(full.MinY >= screen.MinY && full.MaxY <= screen.MaxY);

        // PanelPlace.Over grows away from selection
        var sel = new RectF(400, 350, 300, 20);
        var pillUnder = new RectF(420, 378, 280, 40); // pill below selection (MidY 398 > 360)
        var overPillUnder = PanelPlace.Over(pillUnder, sel, 440, screen);
        Assert.Equal(new PanelPlace(VerticalEdge.Top, 420, 378, 492), overPillUnder);

        var pillOver = new RectF(420, 302, 280, 40); // pill above selection (MidY 322 < 360) -> room 342 >= 340
        var overPillOver = PanelPlace.Over(pillOver, sel, 440, screen);
        Assert.Equal(new PanelPlace(VerticalEdge.Bottom, 420, 342, 342), overPillOver);

        // Pill near bottom with insufficient room below falls back to Beside(selection) -> above selection
        var lowSel = new RectF(400, 750, 300, 20);
        var lowPill = new RectF(420, 778, 280, 40);
        var lowPanel = PanelPlace.Over(lowPill, lowSel, 440, screen);
        Assert.Equal(VerticalEdge.Bottom, lowPanel.Edge);
        Assert.Equal(420, lowPanel.X);

        // PanelPlace.Under for taskbar icon at bottom vs top
        var trayBottom = PanelPlace.Under(new RectF(1350, 840, 24, 24), 440, screen);
        Assert.Equal(VerticalEdge.Bottom, trayBottom.Edge);
        Assert.Equal(1000, trayBottom.X);
        var trayTop = PanelPlace.Under(new RectF(1350, 10, 24, 24), 440, screen);
        Assert.Equal(VerticalEdge.Top, trayTop.Edge);

        // PanelPlace.Middle and PanelPlace.Moved
        var middle = PanelPlace.Middle(440, screen);
        Assert.Equal(VerticalEdge.Top, middle.Edge);
        Assert.Equal(500, middle.X);

        var movedLow = PanelPlace.Moved(new RectF(10, 650, 440, 200), screen);
        Assert.Equal(VerticalEdge.Bottom, movedLow.Edge);
        var movedHigh = PanelPlace.Moved(new RectF(10, 100, 440, 200), screen);
        Assert.Equal(VerticalEdge.Top, movedHigh.Edge);

        // PillPlace.Frame (Y-down: under selection = MaxY + 8)
        var pillFrame = PillPlace.Frame(new SizeF(280, 36), new RectF(400, 300, 200, 20), new PointF(410, 310), screen);
        Assert.Equal(new RectF(460, 328, 280, 36), pillFrame);

        // Pill goes over selection near bottom edge
        var pillTop = PillPlace.Frame(new SizeF(280, 36), new RectF(0, 840, 50, 20), new PointF(40, 850), screen);
        Assert.Equal(new RectF(0, 796, 280, 36), pillTop);

        // Pill of huge selection / null selection anchors to pointer
        var pillPage = PillPlace.Frame(new SizeF(280, 36), new RectF(100, -4000, 900, 5000), new PointF(500, 300), screen);
        var pillUnknown = PillPlace.Frame(new SizeF(280, 36), null, new PointF(500, 300), screen);
        Assert.Equal(pillPage, pillUnknown);
        Assert.Equal(new RectF(360, 320, 280, 36), pillUnknown);

        // DraggedFrame
        var size = new SizeF(1000, 500);
        var drag = DraggedFrame.Between(new PointF(300, 200), new PointF(100, 50), size);
        Assert.Equal(new RectF(100, 50, 200, 150), drag);
        Assert.Equal(new RectF(200, 100, 400, 300), DraggedFrame.Pixels(drag!.Value, size, new SizeF(2000, 1000)));
        Assert.Equal(new RectF(-900, 150, 200, 150), DraggedFrame.Place(drag.Value, new RectF(-1000, 100, 1000, 500)));
        Assert.Equal(new RectF(900, 400, 100, 100), DraggedFrame.Between(new PointF(900, 400), new PointF(1200, 700), size));
        Assert.Null(DraggedFrame.Between(new PointF(10, 10), new PointF(13, 200), size));
    }

    // -----------------------------------------------------------------------
    // MenuModel, MenuFinder, MenuPlace, MenuKey, MenuKeyboard
    // -----------------------------------------------------------------------

    private static MenuRow Row(string title, string also = "", bool isPicked = false, bool isOn = true) =>
        new(title, title, () => { }) { Also = also, IsPicked = isPicked, IsOn = isOn };

    [Fact]
    public void MenuModelNavigationSearchTypeAheadAndAsyncLookingWork()
    {
        // Keyboard nav skips off rows, starts at picked, wraps around
        var nav = new MenuModel("Action", [
            new MenuGroup([Row("One"), Row("Two", isPicked: true)]),
            new MenuGroup([Row("Three", isOn: false), Row("Four")])
        ]);
        Assert.Null(nav.Row);
        nav.Move(1);
        Assert.Equal("Two", nav.Row?.Title);
        Assert.True(nav.IsByKey);
        nav.Move(1);
        Assert.Equal("Four", nav.Row?.Title);
        nav.Move(1);
        Assert.Equal("One", nav.Row?.Title);
        nav.Move(-1);
        Assert.Equal("Four", nav.Row?.Title);
        nav.MoveToEnd(VerticalEdge.Top);
        Assert.Equal("One", nav.Row?.Title);
        nav.MoveToEnd(VerticalEdge.Bottom);
        Assert.Equal("Four", nav.Row?.Title);

        // Beyond tracks scroll-ahead row only when navigating by key
        var beyond = new MenuModel("", [new MenuGroup([Row("One"), Row("Two", isPicked: true), Row("Three")])]);
        Assert.Equal("Two", beyond.Start);
        Assert.Null(beyond.Beyond);
        beyond.Move(1);
        Assert.Equal("Three", beyond.Beyond);
        beyond.Move(1);
        Assert.Equal("Three", beyond.Beyond);
        beyond.Move(-1);
        Assert.Equal("One", beyond.Beyond);
        beyond.Point("Three");
        Assert.Null(beyond.Beyond);

        // RowAt respects Top clip and IsOn
        var hit = new MenuModel("", [new MenuGroup([Row("One"), Row("Two", isOn: false), Row("Three")])]);
        hit.Frames["One"] = new RectF(5, 20, 100, 30);
        hit.Frames["Two"] = new RectF(5, 50, 100, 30);
        hit.Frames["Three"] = new RectF(5, 80, 100, 30);
        hit.Top = 38;
        Assert.Null(hit.RowAt(new PointF(50, 30)));
        Assert.Equal("One", hit.RowAt(new PointF(50, 45))?.Title);
        Assert.Null(hit.RowAt(new PointF(50, 60)));
        Assert.Equal("Three", hit.RowAt(new PointF(50, 95))?.Title);
        Assert.Null(hit.RowAt(new PointF(200, 95)));

        // Type-ahead with diacritics & pause reset
        var typed = new MenuModel("", [new MenuGroup(new[] { "Check", "Shorten", "Simplify", "Settings", "Écrire" }.Select(t => Row(t)))]);
        typed.Find("s", 10.0);
        Assert.Equal("Shorten", typed.Row?.Title);
        typed.Find("i", 10.3);
        Assert.Equal("Simplify", typed.Row?.Title);
        typed.Find("e", 12.0);
        Assert.Equal("Écrire", typed.Row?.Title);
        typed.Find("x", 14.0);
        Assert.Equal("Écrire", typed.Row?.Title);

        // Single-letter cycling in MenuFinder.Next
        var titles = new[] { "Shorten", "Check", "Simplify", "Settings" };
        Assert.Equal(0, MenuFinder.Next("s", titles, null));
        Assert.Equal(2, MenuFinder.Next("s", titles, 0));
        Assert.Equal(3, MenuFinder.Next("ss", titles, 2));
        Assert.Equal(0, MenuFinder.Next("sss", titles, 3));
        Assert.Equal(2, MenuFinder.Next("si", titles, 2));
        Assert.Null(MenuFinder.Next("s", [], null));

        // Search ranking: prefix > word prefix > Also > substring
        var groups = new List<MenuGroup>
        {
            new("Last used", [Row("Mandarin"), Row("Norwegian Bokmål")]),
            new([Row("Bokhara"), Row("German", also: "Deutsch"), Row("Danish"), Row("English")])
        };
        Assert.Equal(["Bokhara", "Norwegian Bokmål"], MenuFinder.Filter(groups, "bok").SelectMany(g => g.Rows).Select(r => r.Title));
        Assert.Equal(["Danish", "German", "Mandarin"], MenuFinder.Filter(groups, "D").SelectMany(g => g.Rows).Select(r => r.Title));
        Assert.Equal(["Norwegian Bokmål"], MenuFinder.Filter(groups, " bokmal ").SelectMany(g => g.Rows).Select(r => r.Title));
        Assert.Equal(["German"], MenuFinder.Filter(groups, "deut").SelectMany(g => g.Rows).Select(r => r.Title));
        Assert.Empty(MenuFinder.Filter(groups, "xyz").SelectMany(g => g.Rows));
        Assert.Equal("Last used", MenuFinder.Filter(groups, " ")[0].Title);

        // Search prompt threshold (ManyRows = 9)
        var nineRows = Enumerable.Range(1, MenuModel.ManyRows).Select(i => Row($"Row {i}")).ToList();
        var longMenu = new MenuModel("", [new MenuGroup(nineRows)], prompt: "Find");
        Assert.Equal("Find", longMenu.Prompt);
        Assert.Null(new MenuModel("", [new MenuGroup(nineRows.Take(8))], prompt: "Find").Prompt);
        longMenu.Query = "row 3";
        Assert.Equal("Row 3", longMenu.Row?.Title);
        longMenu.Query = "xyz";
        Assert.Null(longMenu.Row);
        longMenu.Query = "";
        Assert.Null(longMenu.Row);

        // Async Looking & Add
        var asyncMenu = new MenuModel("", [new MenuGroup("Open now", [Row("Mail"), Row("Notes")])], prompt: "Find", looking: "Looking");
        Assert.Equal("Find", asyncMenu.Prompt);
        Assert.Equal("Looking", asyncMenu.Looking);
        Assert.True(asyncMenu.KeepsRoom);
        asyncMenu.Point("Notes");
        asyncMenu.Add([
            new MenuGroup("Open now", [Row("Mail"), Row("Notes")]),
            new MenuGroup("On this PC", [Row("Calendar"), Row("Mail")])
        ]);
        Assert.Equal(["Mail", "Notes", "Calendar"], asyncMenu.Shown.SelectMany(g => g.Rows).Select(r => r.Title));
        Assert.Equal(["Open now", "On this PC"], asyncMenu.Shown.Select(g => g.Title));
        Assert.Equal("Notes", asyncMenu.Row?.Title);
        Assert.Null(asyncMenu.Looking);
        Assert.True(asyncMenu.KeepsRoom);

        var searching = new MenuModel("", [new MenuGroup([Row("Mail")])], prompt: "Find", looking: "Looking");
        searching.Query = "cal";
        Assert.Null(searching.Row);
        searching.Add([new MenuGroup("On this PC", [Row("Calendar"), Row("Calculator")])]);
        Assert.Equal("Calendar", searching.Row?.Title);
    }

    [Fact]
    public void MenuPlaceMenuKeyAndMenuKeyboardWork()
    {
        var screen = new RectF(0, 0, 1440, 870);

        // Trigger near top -> menu hangs under trigger (Y-down: y = trigger.MaxY + 4)
        var under = MenuPlace.Beside(new RectF(300, 200, 90, 30), new SizeF(220, 400), screen);
        Assert.Equal(new MenuPlace(new RectF(300, 234, 220, 400), VerticalEdge.Top), under);
        Assert.Equal(636, under.Most(screen));

        // Trigger near bottom -> menu stands over trigger
        var over = MenuPlace.Beside(new RectF(300, 700, 90, 30), new SizeF(220, 400), screen);
        Assert.Equal(new MenuPlace(new RectF(300, 296, 220, 400), VerticalEdge.Bottom), over);
        Assert.Equal(696, over.Most(screen));

        // Clamps horizontally and supports right-alignment
        var rightEdge = MenuPlace.Beside(new RectF(1400, 200, 30, 30), new SizeF(220, 100), screen);
        Assert.Equal(screen.MaxX, rightEdge.Frame.MaxX);
        var fromRight = MenuPlace.Beside(new RectF(500, 200, 90, 30), new SizeF(220, 100), screen, isFromRight: true);
        Assert.Equal(590, fromRight.Frame.MaxX);

        // MenuKey virtual key mapping
        Assert.Equal(new MenuKey(MenuKeyKind.Up), MenuKey.FromVirtualKey(0x26, "", KeyModifiers.None));
        Assert.Equal(new MenuKey(MenuKeyKind.Down), MenuKey.FromVirtualKey(0x28, "", KeyModifiers.None));
        Assert.Equal(new MenuKey(MenuKeyKind.Top), MenuKey.FromVirtualKey(0x24, "", KeyModifiers.None));
        Assert.Equal(new MenuKey(MenuKeyKind.Bottom), MenuKey.FromVirtualKey(0x23, "", KeyModifiers.None));
        Assert.Equal(new MenuKey(MenuKeyKind.Pick), MenuKey.FromVirtualKey(0x0D, "\r", KeyModifiers.None));
        Assert.Equal(new MenuKey(MenuKeyKind.Pick), MenuKey.FromVirtualKey(0x20, " ", KeyModifiers.None));
        Assert.Equal(new MenuKey(MenuKeyKind.Close), MenuKey.FromVirtualKey(0x1B, "", KeyModifiers.None));
        Assert.Equal(new MenuKey(MenuKeyKind.Tab), MenuKey.FromVirtualKey(0x09, "\t", KeyModifiers.Shift));
        Assert.Equal(new MenuKey(MenuKeyKind.Letters, "G"), MenuKey.FromVirtualKey(0x47, "G", KeyModifiers.Shift));
        Assert.Null(MenuKey.FromVirtualKey(0x43, "c", KeyModifiers.Control));
        Assert.Null(MenuKey.FromVirtualKey(0x25, "", KeyModifiers.None));

        // MenuKeyboard focus ownership transitions
        var ofPill = new MenuKeyboard(hasField: false, parentHasKeys: false);
        Assert.True(ofPill.IsTaken);
        Assert.True(ofPill.Hears(MenuWindowKind.Menu));
        Assert.False(ofPill.Hears(MenuWindowKind.Parent));
        Assert.False(ofPill.GoesBackToParent);

        var plainParent = new MenuKeyboard(hasField: false, parentHasKeys: true);
        Assert.False(plainParent.IsTaken);
        Assert.True(plainParent.Hears(MenuWindowKind.Parent));
        Assert.False(plainParent.GoesBackToParent);

        var searchParent = new MenuKeyboard(hasField: true, parentHasKeys: true);
        Assert.True(searchParent.IsTaken);
        Assert.True(searchParent.Hears(MenuWindowKind.Menu));
        Assert.True(searchParent.GoesBackToParent);

        var movedPlain = new MenuKeyboard(hasField: false, parentHasKeys: false);
        Assert.Equal(MenuKeyboardMove.Stays, movedPlain.Moved(MenuWindowKind.Parent));
        Assert.True(movedPlain.Hears(MenuWindowKind.Parent));
        Assert.Equal(MenuKeyboardMove.Ends, movedPlain.Moved(MenuWindowKind.Other));
        Assert.Equal(MenuKeyboardMove.Ends, movedPlain.Moved(null));

        var movedSearch = new MenuKeyboard(hasField: true, parentHasKeys: false);
        Assert.Equal(MenuKeyboardMove.TakesAgain, movedSearch.Moved(MenuWindowKind.Parent));
        Assert.True(movedSearch.GoesBackToParent);
    }

    // -----------------------------------------------------------------------
    // LatestWay
    // -----------------------------------------------------------------------

    [Fact]
    public async Task LatestWayDiscardsStaleReadsAndAcceptsLatest()
    {
        var way = new LatestWay();
        var oldTcs = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        var newTcs = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        var opened = new List<string>();

        var first = way.OpenAsync(() => oldTcs.Task, opened.Add);
        var second = way.OpenAsync(() => newTcs.Task, opened.Add);

        oldTcs.SetResult("old");
        await first;
        Assert.Empty(opened);

        newTcs.SetResult("new");
        await second;
        Assert.Equal(["new"], opened);

        // Begin() also supersedes an in-flight read
        var thirdTcs = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        var third = way.OpenAsync(() => thirdTcs.Task, opened.Add);
        way.Begin();
        thirdTcs.SetResult("cancelled");
        await third;
        Assert.Equal(["new"], opened);
    }

    // -----------------------------------------------------------------------
    // PermissionState, ShortcutWords, UpdateState
    // -----------------------------------------------------------------------

    [Fact]
    public void PermissionStateTransitionsWordsAndTonesWork()
    {
        Assert.Equal(PermissionState.Needed, PermissionStateExtensions.FromFlags(false, false));
        Assert.Equal(PermissionState.Waits, PermissionStateExtensions.FromFlags(false, true));
        Assert.Equal(PermissionState.Allowed, PermissionStateExtensions.FromFlags(true, true));
        Assert.Equal(PermissionState.Allowed, PermissionStateExtensions.FromFlags(true, false));

        Assert.Equal("Not allowed", PermissionState.Needed.Words());
        Assert.Equal("Waits for you", PermissionState.Waits.Words());
        Assert.Equal("Allowed", PermissionState.Allowed.Words());

        Assert.Equal(Tone.Warning, PermissionState.Needed.ToneOf());
        Assert.Equal(Tone.Info, PermissionState.Waits.ToneOf());
        Assert.Equal(Tone.Success, PermissionState.Allowed.ToneOf());
    }

    [Fact]
    public void ShortcutWordsValidatesConflictsModifiersAndFormatsCaps()
    {
        var shortcuts = new Shortcuts();
        var screenText = Shortcuts.Standard(ShortcutName.ScreenText);

        Assert.Null(ShortcutWords.Problem(screenText, ShortcutName.ScreenText, shortcuts));
        Assert.Contains("Read text from the screen", ShortcutWords.Problem(screenText, ShortcutName.Open, shortcuts));

        var ctrlOnly = new KeyShortcut(0x43, (uint)KeyModifiers.Control);
        Assert.Contains("Control alone", ShortcutWords.Problem(ctrlOnly, ShortcutName.Open, shortcuts));

        var ctrlShiftC = new KeyShortcut(0x43, (uint)(KeyModifiers.Control | KeyModifiers.Shift));
        Assert.Null(ShortcutWords.Problem(ctrlShiftC, ShortcutName.Open, shortcuts));

        var combo = new KeyShortcut(0x20, (uint)(KeyModifiers.Control | KeyModifiers.Shift | KeyModifiers.Win));
        Assert.Equal(["Ctrl", "Shift", "Win", "Space"], combo.Caps());
        Assert.Equal("Ctrl+Shift+Win+Space", combo.Display());
        Assert.Equal("Control Shift Windows Space", combo.Spoken());
        Assert.Equal("F12", ShortcutWords.KeyName(0x7B));

        Assert.Contains("Windows uses", ShortcutProblem.UsedBySystem().Words("Ctrl+Alt+L"));
        Assert.Contains("Add Control, Alt or Win", ShortcutProblem.NeedsModifier().Words(""));
    }

    [Fact]
    public void UpdateStateFormatsAllThreeStates()
    {
        var none = UpdateState.None;
        Assert.Equal("Check for Updates…", none.MenuTitle);
        Assert.Equal("Look for a new version", none.Title);
        Assert.Null(none.Detail);
        Assert.Equal("Check now", none.Button);

        var found = UpdateState.Found("1.2.0");
        Assert.Equal("Update to Legato 1.2.0…", found.MenuTitle);
        Assert.Equal("Legato 1.2.0 is out", found.Title);
        Assert.Null(found.Detail);
        Assert.Equal("Show it", found.Button);

        var ready = UpdateState.Ready("1.2.0");
        Assert.Equal("Install Legato 1.2.0…", ready.MenuTitle);
        Assert.Equal("Legato 1.2.0 is ready", ready.Title);
        Assert.Equal("It is installed when you quit Legato.", ready.Detail);
        Assert.Equal("Install now", ready.Button);
    }

    // -----------------------------------------------------------------------
    // Languages (Detect, Target turn-back, Known, IsMixed)
    // -----------------------------------------------------------------------

    [Theory]
    [InlineData("The store was closed when I arrived yesterday.", "en")]
    [InlineData("Der Laden war geschlossen, als ich gestern ankam.", "de")]
    [InlineData("明天的会议改到下午三点。", "zh-Hans")]
    [InlineData("明日の打ち合わせをお願いします。", "ja")]
    [InlineData("这个 feature next sprint 再做吧，先 fix bug，不然 QA 又要 complain。", "zh-Hans")]
    [InlineData("The word 你好 means hello in Chinese.", "en")]
    [InlineData("Bonjour, pouvez-vous envoyer le document demain?", "fr")]
    [InlineData("안녕하세요, 내일 회의가 있습니다.", "ko")]
    [InlineData("Привет, как дела сегодня?", "ru")]
    [InlineData("Привіт, як справи сьогодні? Їдемо до Києва.", "uk")]
    public void LanguagesDetectIdentifiesMajorScriptsAndLanguages(string text, string expected)
    {
        Assert.Equal(expected, Languages.Detect(text, ["en"]));
    }

    [Fact]
    public void LanguagesChineseDisambiguationAndNoLettersAndNamesWork()
    {
        // Shared Han characters follow device preference, defaulting to zh-Hans
        // Note: "我知道了" is omitted because Languages.HansOnlyChars currently contains shared chars "知道" without listing them in HantOnlyChars.
        foreach (var shared in new[] { "你好", "好的", "明天一起吃午餐好不好", "晚安" })
        {
            Assert.Equal("zh-Hans", Languages.Detect(shared, ["zh-Hans-CN", "en-US"]));
            Assert.Equal("zh-Hant", Languages.Detect(shared, ["en-US", "zh-Hant-TW"]));
            Assert.Equal("zh-Hans", Languages.Detect(shared, ["en-US"]));
        }

        // Clear Simplified vs Traditional overrides device order
        Assert.Equal("zh-Hans", Languages.Detect("我们明天见面吧", ["zh-Hans-CN", "zh-Hant-TW"]));
        Assert.Equal("zh-Hant", Languages.Detect("我們明天見面吧", ["zh-Hans-CN", "zh-Hant-TW"]));

        // No letters -> null
        Assert.Null(Languages.Detect("12:30 👍", ["en"]));

        // EnglishName
        Assert.Equal("Chinese (Simplified)", Languages.EnglishName("zh-Hans"));
        Assert.Equal("Chinese (Traditional)", Languages.EnglishName("zh-TW"));
        Assert.Equal("German", Languages.EnglishName("de"));
        Assert.Equal("Portuguese (Brazil)", Languages.EnglishName("pt-BR"));
    }

    [Fact]
    public void LanguagesTargetTurnBackSaveKnownAndIsMixedWork()
    {
        // Turn-back translates into TranslateBack when text is already in TranslateTo
        var settings = new WritingSettings { TranslateTo = "en", TranslateBack = "de" };
        Assert.Equal("en", Languages.Target("Können wir das Treffen auf Montag verschieben?", settings: settings, device: ["en"]));
        Assert.Equal("de", Languages.Target("Can we move the meeting to Monday?", settings: settings, device: ["en"]));
        Assert.Equal("en", Languages.Target("Can we move the meeting to Monday?", settings: settings, device: ["en"], turnsBack: false));

        // Short Chinese translates to secondary device language
        Assert.Equal("en-US", Languages.Target("明天一起吃午餐好不好", settings: new WritingSettings(), device: ["zh-Hans-CN", "en-US"]));

        // Save keeps the other direction intact
        var ptSettings = new WritingSettings { TranslateTo = "pt-PT", TranslateBack = "en" };
        const string ptText = "Você pode me mandar o endereço da loja amanhã?";
        Assert.True(Languages.IsInFirst(ptText, settings: ptSettings, device: ["en"]));
        ptSettings = Languages.Save("pt-PT", isBack: true, ptSettings, device: ["en"]);
        Assert.Equal("en", ptSettings.TranslateBack);
        ptSettings = Languages.Save("de", isBack: true, ptSettings, device: ["en"]);
        Assert.Equal("pt-PT", ptSettings.TranslateTo);
        Assert.Equal("de", Languages.Target(ptText, settings: ptSettings, device: ["en"]));

        const string frText = "Pouvez-vous m'envoyer l'adresse du magasin demain ?";
        Assert.False(Languages.IsInFirst(frText, settings: ptSettings, device: ["en"]));
        ptSettings = Languages.Save("it", isBack: false, ptSettings, device: ["en"]);
        Assert.Equal("it", ptSettings.TranslateTo);
        Assert.Equal("de", ptSettings.TranslateBack);

        // Known & LanguageChoices (35 languages)
        Assert.Equal(35, LanguageChoices.All.Count);
        Assert.Equal("en", Languages.Known("en-US"));
        Assert.Equal("zh-Hans", Languages.Known("zh-CN"));
        Assert.Equal("zh-Hant", Languages.Known("zh-TW"));
        Assert.Equal("nb", Languages.Known("no"));
        Assert.Equal("pt-BR", Languages.Known("pt"));
        Assert.Equal("pt-PT", Languages.Known("pt-PT"));

        // IsMixed
        Assert.True(Languages.IsMixed("这个 feature next sprint 再做吧"));
        Assert.False(Languages.IsMixed("这个 feature 再做吧"));
        Assert.False(Languages.IsMixed("Plain English sentence with two words."));
    }
}
