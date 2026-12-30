#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoDesk;
using LegatoWin.AppState;
using LegatoWin.Design;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;

namespace LegatoWin.Panel;

/// <summary>
/// Renders one model's streaming answer (primary or compared):
/// - WaitLines shimmer before first tokens, or dimmed previous answer on retry/switch
/// - StreamingTextBlock with live fade-in, spoken-word highlight, and diff toggle
/// - Stopped-early hint, VoiceHint, and ToolRow (Stop + Writing shimmer OR Speak / Copy / Try again /
///   Show changes / compared Replace + right-aligned SourceLine).
/// Ported 1:1 from LegatoMac/Panel/Parts/AnswerBox.swift.
/// </summary>
public sealed class AnswerBox : UserControl
{
    private readonly DeskModel _app;
    private readonly PanelModel _model;
    private readonly PanelBounds _bounds;
    private readonly PanelAnswer _answer;

    private readonly StackPanel _rootStack;
    private readonly Grid _bodyHost;
    private readonly WaitLines _waitLines;
    private readonly StreamingTextBlock _streamingText;
    private readonly HintLine _stoppedBeforeHint;
    private readonly HintLine _stoppedMidHint;
    private readonly PanelProblem _engineStartView;
    private readonly ContentPresenter _problemHost;
    private readonly Hairline _voiceConsentHairline;
    private readonly VoiceHint _voiceHint;

    // ToolRow
    private readonly Grid _toolRowGrid;
    private readonly GlideArea _toolGlide;
    private readonly StackPanel _toolButtonsStack;
    private readonly PanelIconButton _stopButton;
    private readonly TextBlock _writingMark;
    private readonly SpeakIconButton _speakButton;
    private readonly CopyIconButton _copyButton;
    private readonly PanelIconButton _againButton;
    private readonly PanelIconButton _changesButton;
    private readonly Button _comparedReplaceButton;
    private readonly TextBlock _comparedReplaceText;
    private readonly SourceLine _sourceLine;

    private WritingProblem? _renderedProblem;
    private ActionRunPhaseKind _lastPhaseKind = ActionRunPhaseKind.Idle;
    private double _minWorkingHeight;
    private bool _shimmerActive;

    public PanelAnswer Answer => _answer;
    public StreamingTextBlock TextView => _streamingText;

    private bool IsMain => _answer.Pick is null;

    public AnswerBox(DeskModel app, PanelModel model, PanelBounds bounds, PanelAnswer answer)
    {
        _app = app;
        _model = model;
        _bounds = bounds;
        _answer = answer;

        _engineStartView = new PanelProblem(
            "The engine is starting",
            "This can take a minute. The answer comes by itself.",
            tone: null)
        {
            Visibility = Visibility.Collapsed,
        };

        _problemHost = new ContentPresenter
        {
            HorizontalAlignment = HorizontalAlignment.Stretch,
            Visibility = Visibility.Collapsed,
        };

        _stoppedBeforeHint = new HintLine("It was stopped before the first word.", Tone.Warning)
        {
            Visibility = Visibility.Collapsed,
        };

        _waitLines = new WaitLines
        {
            LineHeight = StreamingTextBlock.LineHeightFor(_model.TextSize),
            Visibility = Visibility.Collapsed,
        };

        _streamingText = new StreamingTextBlock
        {
            Visibility = Visibility.Collapsed,
        };

        _bodyHost = new Grid { HorizontalAlignment = HorizontalAlignment.Stretch };
        _bodyHost.Children.Add(_waitLines);
        _bodyHost.Children.Add(_streamingText);
        _bodyHost.SizeChanged += (_, e) =>
        {
            if (_answer.Run.IsWorking && e.NewSize.Height > _minWorkingHeight)
            {
                _minWorkingHeight = e.NewSize.Height;
            }
        };

        _stoppedMidHint = new HintLine("You stopped it here. The answer is not complete.", Tone.Warning)
        {
            Visibility = Visibility.Collapsed,
        };

        _voiceConsentHairline = new Hairline
        {
            Margin = new Thickness(-PanelUi.Edge, 4, -PanelUi.Edge, 4),
            Visibility = Visibility.Collapsed,
        };

        _voiceHint = new VoiceHint(_app, _model, _answer.Id)
        {
            Visibility = Visibility.Collapsed,
        };

        // ToolRow
        _stopButton = new PanelIconButton("Stop", "stop.circle", _answer.Stop, keys: IsMain ? "Ctrl+." : null, hasKeys: _bounds.HasKeys);

        _writingMark = new TextBlock
        {
            Text = "Writing",
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            VerticalAlignment = VerticalAlignment.Center,
            Margin = new Thickness(4, 0, 4, 0),
        };
        AutomationProperties.SetAccessibilityView(_writingMark, Microsoft.UI.Xaml.Automation.Peers.AccessibilityView.Raw);

        _speakButton = new SpeakIconButton(_model, _answer.Id, () => _model.Speak(_answer));
        _copyButton = new CopyIconButton(_model, string.Empty, _answer.Id, _bounds.HasKeys);
        _againButton = new PanelIconButton("Try again", "arrow.clockwise", () => _model.Again(_answer), keys: IsMain ? "Ctrl+T" : null, hasKeys: _bounds.HasKeys);
        _changesButton = new PanelIconButton("Show what changed", "plus.forwardslash.minus", () => _answer.ShowsChanges = !_answer.ShowsChanges);

        _comparedReplaceText = new TextBlock
        {
            Text = "Replace",
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            VerticalAlignment = VerticalAlignment.Center,
        };
        _comparedReplaceButton = new Button
        {
            Content = _comparedReplaceText,
            MinHeight = 30,
            Padding = new Thickness(8, 0, 8, 0),
            CornerRadius = new CornerRadius(10),
            UseSystemFocusVisuals = false,
            Visibility = Visibility.Collapsed,
        };
        PanelUi.ApplyStyle(_comparedReplaceButton, "ArcQuietButtonStyle");
        _comparedReplaceButton.MinHeight = 30;
        _comparedReplaceButton.Padding = new Thickness(8, 0, 8, 0);
        _comparedReplaceButton.CornerRadius = new CornerRadius(10);
        ArcFocusRing.SetRadius(_comparedReplaceButton, 10);
        GlideArea.SetTrack(_comparedReplaceButton, true);
        ToolTipService.SetToolTip(_comparedReplaceButton, "Put this answer in the place of your text");
        _comparedReplaceButton.Click += (_, _) => _model.Replace(_answer.Run.Answer);

        _toolButtonsStack = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 0,
            VerticalAlignment = VerticalAlignment.Center,
        };
        _toolButtonsStack.Children.Add(_stopButton);
        _toolButtonsStack.Children.Add(_writingMark);
        _toolButtonsStack.Children.Add(_speakButton);
        _toolButtonsStack.Children.Add(_copyButton);
        _toolButtonsStack.Children.Add(_againButton);
        _toolButtonsStack.Children.Add(_changesButton);
        _toolButtonsStack.Children.Add(_comparedReplaceButton);

        _toolGlide = new GlideArea
        {
            Radius = 10,
            VerticalAlignment = VerticalAlignment.Center,
        };
        _toolGlide.Children.Add(_toolButtonsStack);

        _sourceLine = new SourceLine
        {
            HorizontalAlignment = HorizontalAlignment.Right,
            VerticalAlignment = VerticalAlignment.Center,
        };

        _toolRowGrid = new Grid
        {
            MinHeight = 30,
            ColumnSpacing = 12,
            Margin = new Thickness(-8, 0, 0, 0),
        };
        _toolRowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        _toolRowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        Grid.SetColumn(_toolGlide, 0);
        Grid.SetColumn(_sourceLine, 1);
        _toolRowGrid.Children.Add(_toolGlide);
        _toolRowGrid.Children.Add(_sourceLine);

        _rootStack = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 8,
            Padding = new Thickness(PanelUi.Edge, 14, PanelUi.Edge, 6),
        };
        _rootStack.Children.Add(_engineStartView);
        _rootStack.Children.Add(_problemHost);
        _rootStack.Children.Add(_stoppedBeforeHint);
        _rootStack.Children.Add(_bodyHost);
        _rootStack.Children.Add(_stoppedMidHint);
        _rootStack.Children.Add(_voiceConsentHairline);
        _rootStack.Children.Add(_voiceHint);
        _rootStack.Children.Add(_toolRowGrid);

        Content = _rootStack;
        IsTabStop = false;

        Loaded += (_, _) =>
        {
            _toolGlide.RefreshItems();
            Refresh();
        };
        Unloaded += (_, _) => SetWritingShimmer(false);
        ActualThemeChanged += (_, _) => ApplyTheme();

        Refresh();
    }

    public void Refresh()
    {
        ActionRun run = _answer.Run;
        bool isEmpty = string.IsNullOrEmpty(run.Answer);
        bool isUnsent = IsMain && isEmpty && run.Problem?.IsBeforeSending == true;

        _rootStack.Padding = new Thickness(PanelUi.Edge, 14, PanelUi.Edge, isUnsent ? 14 : 6);
        AutomationProperties.SetName(this, _answer.Source?.Words() ?? "Answer");

        if (run.Phase.Kind == ActionRunPhaseKind.Done && _lastPhaseKind != ActionRunPhaseKind.Done && IsMain)
        {
            PanelUi.Announce(this, "The answer is ready", "LegatoAnswerReady");
        }
        _lastPhaseKind = run.Phase.Kind;

        bool showEngineStart = _answer.IsStarting && isEmpty;
        bool showProblem = !showEngineStart && run.Problem is not null;
        bool showStoppedBefore = !showEngineStart && !showProblem && isEmpty && run.Phase.Kind == ActionRunPhaseKind.Idle;
        bool showBody = !showEngineStart && !showProblem && !showStoppedBefore;

        _engineStartView.Visibility = showEngineStart ? Visibility.Visible : Visibility.Collapsed;
        if (showEngineStart)
        {
            _engineStartView.Update(
                "The engine is starting",
                _model.IsChanged
                    ? "This can take a minute. Start again with the text that you changed."
                    : "This can take a minute. The answer comes by itself.",
                tone: null);
        }

        _problemHost.Visibility = showProblem ? Visibility.Visible : Visibility.Collapsed;
        if (showProblem && run.Problem is { } prob)
        {
            if (!Equals(_renderedProblem, prob))
            {
                _renderedProblem = prob;
                _problemHost.Content = new ProblemBox(
                    _app,
                    prob,
                    IsMain,
                    onAgain: () => _model.Again(_answer),
                    change: () => _model.ChangeSince(_answer));
            }
        }
        else
        {
            _renderedProblem = null;
            _problemHost.Content = null;
        }

        _stoppedBeforeHint.Visibility = showStoppedBefore ? Visibility.Visible : Visibility.Collapsed;
        _bodyHost.Visibility = showBody ? Visibility.Visible : Visibility.Collapsed;
        _stoppedMidHint.Visibility = showBody && run.Phase.Kind == ActionRunPhaseKind.Stopped
            ? Visibility.Visible
            : Visibility.Collapsed;

        if (showBody)
        {
            PanelAnswer.Seen? old = isEmpty ? _answer.OldAnswer : null;
            bool showWait = isEmpty && old is null;

            _waitLines.Visibility = showWait ? Visibility.Visible : Visibility.Collapsed;
            _streamingText.Visibility = showWait ? Visibility.Collapsed : Visibility.Visible;

            if (showWait)
            {
                _waitLines.LineHeight = StreamingTextBlock.LineHeightFor(_model.TextSize);
            }
            else
            {
                bool isSpoken = _model.Voice.SpeakingId == _answer.Id && !_answer.ShowsChanges;
                _streamingText.Update(
                    text: old?.Text ?? run.Answer,
                    pieces: _answer.ShowsChanges ? run.Changes : [],
                    textSize: _model.TextSize,
                    language: old is null ? _model.AnswerLanguage : old.Language,
                    spokenWord: isSpoken ? _model.Voice.CurrentWord : null,
                    isLive: run.IsWorking,
                    isOld: old is not null,
                    label: old is null ? "Answer" : "Last answer");
            }

            if (run.IsWorking)
            {
                _bodyHost.MinHeight = _minWorkingHeight;
            }
            else
            {
                _minWorkingHeight = 0;
                _bodyHost.MinHeight = 0;
            }
        }
        else
        {
            _minWorkingHeight = 0;
            _bodyHost.MinHeight = 0;
        }

        // Voice hint
        VoiceProblem? voiceProblem = _model.ProblemOfVoice(_answer.Id);
        _voiceConsentHairline.Visibility = voiceProblem is
        {
            Kind: VoiceProblemKind.Model,
            WritingProblem.Kind: WritingProblemKind.NeedsConsent,
        }
            ? Visibility.Visible
            : Visibility.Collapsed;
        _voiceHint.Refresh();

        // ToolRow
        _toolRowGrid.Visibility = isUnsent ? Visibility.Collapsed : Visibility.Visible;
        if (!isUnsent)
        {
            bool workingOrStarting = run.IsWorking || _answer.IsStarting;
            bool isShown = !isEmpty && run.Problem is null;

            _stopButton.Visibility = workingOrStarting ? Visibility.Visible : Visibility.Collapsed;
            _stopButton.UpdateMeta("Stop", IsMain ? "Ctrl+." : null, _bounds.HasKeys);

            _writingMark.Visibility = run.IsWorking ? Visibility.Visible : Visibility.Collapsed;
            SetWritingShimmer(run.IsWorking && IsLoaded);

            _speakButton.Visibility = !workingOrStarting && isShown ? Visibility.Visible : Visibility.Collapsed;
            _speakButton.Refresh();

            _copyButton.Visibility = !workingOrStarting && isShown ? Visibility.Visible : Visibility.Collapsed;
            _copyButton.Update(run.Answer, isEnabled: !_model.IsChanged, hasKeys: _bounds.HasKeys);

            _againButton.Visibility = !workingOrStarting && run.Problem is null ? Visibility.Visible : Visibility.Collapsed;
            _againButton.UpdateMeta("Try again", IsMain ? "Ctrl+T" : null, _bounds.HasKeys);

            bool hasDiff = !workingOrStarting && run.Phase.Kind == ActionRunPhaseKind.Done && run.Changes.Count > 0;
            _changesButton.Visibility = hasDiff ? Visibility.Visible : Visibility.Collapsed;
            if (hasDiff)
            {
                _changesButton.Symbol = _answer.ShowsChanges ? "text.alignleft" : "plus.forwardslash.minus";
                _changesButton.UpdateMeta(
                    _answer.ShowsChanges ? "Show the new text" : "Show what changed",
                    null,
                    false);
            }

            bool showComparedReplace = !workingOrStarting && !IsMain && _model.HasPlace && isShown;
            _comparedReplaceButton.Visibility = showComparedReplace ? Visibility.Visible : Visibility.Collapsed;
            if (showComparedReplace)
            {
                bool canReplace = _answer.CanReplace && !_model.IsChanged;
                _comparedReplaceButton.IsEnabled = canReplace;
            }

            bool isSent = !isEmpty || run.Problem?.IsBeforeSending != true;
            _sourceLine.Update(_answer.Source, isSent);
        }
        else
        {
            SetWritingShimmer(false);
        }

        ApplyTheme();
    }

    private void SetWritingShimmer(bool active)
    {
        if (_shimmerActive == active) return;
        _shimmerActive = active;
        ArcMotion.AnimateShimmer(_writingMark, active, lowOpacity: 0.45f);
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _writingMark.Foreground = ArcTheme.SecondaryBrush(theme);
        bool canReplace = _answer.CanReplace && !_model.IsChanged;
        _comparedReplaceText.Foreground = canReplace
            ? ArcTheme.ForegroundBrush(theme)
            : ArcTheme.TertiaryBrush(theme);
    }
}

/// <summary>
/// Check view: DrawnCheck(32) "No mistakes found", diff text, per-correction reason row with Skip,
/// and ToolRow (Stop + Checking shimmer OR Copy / Check again + SourceLine).
/// Ported 1:1 from LegatoMac/Panel/Parts/AnswerBox.swift CheckBox.
/// </summary>
public sealed class CheckBox : UserControl
{
    private readonly DeskModel _app;
    private readonly PanelModel _model;
    private readonly PanelBounds _bounds;
    private readonly CheckRun _check;
    private readonly PanelAnswer _answer;

    private readonly PanelPart _engineStartPart;
    private readonly PanelProblem _engineStartView;
    private readonly PanelPart _problemPart;
    private readonly ContentPresenter _problemHost;
    private readonly StackPanel _noMistakesRow;
    private readonly DrawnCheck _drawnCheck;
    private readonly TextBlock _noMistakesText;
    private readonly Hairline _afterProblemHairline;
    private readonly PanelPart _diffPart;
    private readonly StreamingTextBlock _diffText;
    private readonly HintLine _stoppedHint;
    private readonly StackPanel _correctionsStack;
    private readonly Hairline _afterCorrectionsHairline;

    private readonly Grid _toolRowContainer;
    private readonly GlideArea _toolGlide;
    private readonly PanelIconButton _stopButton;
    private readonly TextBlock _checkingMark;
    private readonly CopyIconButton _copyButton;
    private readonly PanelIconButton _againButton;
    private readonly SourceLine _sourceLine;

    private WritingProblem? _renderedProblem;
    private string _renderedCorrectionsKey = string.Empty;
    private bool _wasComplete;
    private bool _checkingShimmer;
    private bool _diffShimmer;

    public StreamingTextBlock TextView => _diffText;

    public CheckBox(DeskModel app, PanelModel model, PanelBounds bounds, CheckRun check, PanelAnswer answer)
    {
        _app = app;
        _model = model;
        _bounds = bounds;
        _check = check;
        _answer = answer;

        _engineStartView = new PanelProblem(
            "The engine is starting",
            "This can take a minute. The answer comes by itself.",
            tone: null);
        _engineStartPart = new PanelPart(_engineStartView) { Visibility = Visibility.Collapsed };

        _problemHost = new ContentPresenter { HorizontalAlignment = HorizontalAlignment.Stretch };
        _problemPart = new PanelPart(_problemHost) { Visibility = Visibility.Collapsed };

        _drawnCheck = new DrawnCheck { Size = 32, Draws = true };
        _noMistakesText = new TextBlock
        {
            Text = "No mistakes found",
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Body),
            VerticalAlignment = VerticalAlignment.Center,
        };
        _noMistakesRow = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 12,
            Padding = new Thickness(PanelUi.Edge, 14, PanelUi.Edge, 8),
            VerticalAlignment = VerticalAlignment.Center,
            Visibility = Visibility.Collapsed,
        };
        _noMistakesRow.Children.Add(_drawnCheck);
        _noMistakesRow.Children.Add(_noMistakesText);
        AutomationProperties.SetName(_noMistakesRow, "No mistakes found");

        _afterProblemHairline = new Hairline { Visibility = Visibility.Collapsed };

        _diffText = new StreamingTextBlock();
        _stoppedHint = new HintLine("You stopped it here. The check is not complete.", Tone.Warning)
        {
            Visibility = Visibility.Collapsed,
        };
        var diffStack = new StackPanel { Orientation = Orientation.Vertical, Spacing = 8 };
        diffStack.Children.Add(_diffText);
        diffStack.Children.Add(_stoppedHint);
        _diffPart = new PanelPart(diffStack) { Visibility = Visibility.Collapsed };

        _correctionsStack = new StackPanel { Orientation = Orientation.Vertical, Spacing = 0 };
        _afterCorrectionsHairline = new Hairline { Visibility = Visibility.Collapsed };

        // ToolRow
        _stopButton = new PanelIconButton("Stop", "stop.circle", _model.Stop, keys: "Ctrl+.", hasKeys: _bounds.HasKeys);
        _checkingMark = new TextBlock
        {
            Text = "Checking",
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            VerticalAlignment = VerticalAlignment.Center,
            Margin = new Thickness(4, 0, 4, 0),
        };
        AutomationProperties.SetAccessibilityView(_checkingMark, Microsoft.UI.Xaml.Automation.Peers.AccessibilityView.Raw);

        _copyButton = new CopyIconButton(_model, string.Empty, PanelAnswer.MainId, _bounds.HasKeys);
        _againButton = new PanelIconButton("Check again", "arrow.clockwise", () => _model.Start(isNew: true), keys: "Ctrl+T", hasKeys: _bounds.HasKeys);

        var tools = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 0 };
        tools.Children.Add(_stopButton);
        tools.Children.Add(_checkingMark);
        tools.Children.Add(_copyButton);
        tools.Children.Add(_againButton);

        _toolGlide = new GlideArea { Radius = 10, VerticalAlignment = VerticalAlignment.Center };
        _toolGlide.Children.Add(tools);

        _sourceLine = new SourceLine
        {
            HorizontalAlignment = HorizontalAlignment.Right,
            VerticalAlignment = VerticalAlignment.Center,
        };

        var toolRow = new Grid
        {
            MinHeight = 30,
            ColumnSpacing = 12,
            Margin = new Thickness(-8, 0, 0, 0),
        };
        toolRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        toolRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        Grid.SetColumn(_toolGlide, 0);
        Grid.SetColumn(_sourceLine, 1);
        toolRow.Children.Add(_toolGlide);
        toolRow.Children.Add(_sourceLine);

        _toolRowContainer = new Grid
        {
            Padding = new Thickness(PanelUi.Edge, 0, PanelUi.Edge, 6),
            Children = { toolRow },
        };

        var outer = new StackPanel { Orientation = Orientation.Vertical, Spacing = 0 };
        outer.Children.Add(_engineStartPart);
        outer.Children.Add(_problemPart);
        outer.Children.Add(_noMistakesRow);
        outer.Children.Add(_afterProblemHairline);
        outer.Children.Add(_diffPart);
        outer.Children.Add(_correctionsStack);
        outer.Children.Add(_afterCorrectionsHairline);
        outer.Children.Add(_toolRowContainer);

        Content = outer;
        IsTabStop = false;

        Loaded += (_, _) =>
        {
            _toolGlide.RefreshItems();
            Refresh();
        };
        Unloaded += (_, _) =>
        {
            SetCheckingShimmer(false);
            SetDiffShimmer(false);
        };
        ActualThemeChanged += (_, _) => ApplyTheme();

        Refresh();
    }

    public void Refresh()
    {
        if (_check.IsComplete && !_wasComplete)
        {
            _wasComplete = true;
            PanelUi.Announce(
                this,
                _check.Corrections.Count == 0 ? "No mistakes found" : "The check is ready",
                "LegatoCheckReady");
            if (_check.Corrections.Count == 0)
            {
                _drawnCheck.DrawIn();
            }
        }
        else if (!_check.IsComplete)
        {
            _wasComplete = false;
        }

        bool hasProblem = _check.Problem is not null || _answer.IsStarting;
        bool isUnsent = _check.Corrections.Count == 0 && _check.Problem?.IsBeforeSending == true;
        bool isOnlyDevice = _check.Problem?.Kind is WritingProblemKind.NeedsConsent or WritingProblemKind.NotSetUp;

        _engineStartPart.Visibility = _answer.IsStarting ? Visibility.Visible : Visibility.Collapsed;
        if (_answer.IsStarting)
        {
            _engineStartView.Update(
                "The engine is starting",
                _model.IsChanged
                    ? "This can take a minute. Start again with the text that you changed."
                    : "This can take a minute. The answer comes by itself.",
                tone: null);
        }

        bool showProblem = !_answer.IsStarting && _check.Problem is not null;
        _problemPart.Visibility = showProblem ? Visibility.Visible : Visibility.Collapsed;
        if (showProblem && _check.Problem is { } prob)
        {
            if (!Equals(_renderedProblem, prob))
            {
                _renderedProblem = prob;
                _problemHost.Content = new ProblemBox(
                    _app,
                    prob,
                    isMain: true,
                    onAgain: () => _model.Start(isNew: true),
                    change: () => _model.ChangeSince(_answer));
            }
        }
        else
        {
            _renderedProblem = null;
            _problemHost.Content = null;
        }

        bool noMistakes = _check.IsComplete && _check.Corrections.Count == 0;
        bool showDiff = !noMistakes && ((_check.Problem is null && !_answer.IsStarting) || _check.Corrections.Count > 0);

        _noMistakesRow.Visibility = noMistakes ? Visibility.Visible : Visibility.Collapsed;
        _afterProblemHairline.Visibility = showDiff && hasProblem ? Visibility.Visible : Visibility.Collapsed;
        _diffPart.Visibility = showDiff ? Visibility.Visible : Visibility.Collapsed;

        if (showDiff)
        {
            _diffText.Update(
                text: _check.Source,
                pieces: _check.Changes,
                textSize: _model.TextSize,
                language: _model.AnswerLanguage,
                spokenWord: null,
                isLive: false,
                isOld: false,
                label: "The corrected text");

            SetDiffShimmer(_check.IsWorking && IsLoaded);
            _stoppedHint.Visibility = !_check.IsWorking && !_check.IsComplete && _check.Problem is null
                ? Visibility.Visible
                : Visibility.Collapsed;

            RebuildCorrectionsIfNeeded();
        }
        else
        {
            SetDiffShimmer(false);
            if (_correctionsStack.Children.Count > 0)
            {
                _correctionsStack.Children.Clear();
                _renderedCorrectionsKey = string.Empty;
            }
        }

        bool hasCorrections = showDiff && _check.Corrections.Count > 0;
        _afterCorrectionsHairline.Visibility = hasCorrections ? Visibility.Visible : Visibility.Collapsed;

        _toolRowContainer.Visibility = isUnsent ? Visibility.Collapsed : Visibility.Visible;
        _toolRowContainer.Padding = hasCorrections
            ? new Thickness(PanelUi.Edge, 6, PanelUi.Edge, 6)
            : new Thickness(PanelUi.Edge, 0, PanelUi.Edge, 6);

        if (!isUnsent)
        {
            bool workingOrStarting = _check.IsWorking || _answer.IsStarting;

            _stopButton.Visibility = workingOrStarting ? Visibility.Visible : Visibility.Collapsed;
            _stopButton.UpdateMeta("Stop", "Ctrl+.", _bounds.HasKeys);

            _checkingMark.Visibility = _check.IsWorking ? Visibility.Visible : Visibility.Collapsed;
            SetCheckingShimmer(_check.IsWorking && IsLoaded);

            string? copyable = _model.Copyable;
            _copyButton.Visibility = !workingOrStarting && copyable is not null ? Visibility.Visible : Visibility.Collapsed;
            if (copyable is not null)
            {
                _copyButton.Update(copyable, isEnabled: true, hasKeys: _bounds.HasKeys);
            }

            _againButton.Visibility = !workingOrStarting && _check.Problem is null ? Visibility.Visible : Visibility.Collapsed;
            _againButton.UpdateMeta("Check again", "Ctrl+T", _bounds.HasKeys);

            _sourceLine.Update(isOnlyDevice ? null : _answer.Source, isSent: true);
        }
        else
        {
            SetCheckingShimmer(false);
        }

        ApplyTheme();
    }

    private void RebuildCorrectionsIfNeeded()
    {
        string key = string.Join("|", _check.Corrections.Select(c => $"{c.Place}:{c.Kind}:{c.Reason}"));
        if (key == _renderedCorrectionsKey) return;
        _renderedCorrectionsKey = key;

        _correctionsStack.Children.Clear();
        foreach (Correction correction in _check.Corrections)
        {
            Correction captured = correction;
            _correctionsStack.Children.Add(new Hairline());

            var reasonView = new SuggestionReason(captured.Kind, captured.Reason)
            {
                Margin = new Thickness(0, 9, 0, 9),
                HorizontalAlignment = HorizontalAlignment.Stretch,
            };

            var skipBtn = new Button
            {
                Content = "Skip",
                FontFamily = ArcFonts.UiMedium,
                FontWeight = FontWeights.Medium,
                FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
                MinHeight = 28,
                Padding = new Thickness(10, 0, 10, 0),
                CornerRadius = new CornerRadius(10),
                VerticalAlignment = VerticalAlignment.Center,
                UseSystemFocusVisuals = false,
            };
            PanelUi.ApplyStyle(skipBtn, "ArcPlainButtonStyle");
            skipBtn.FontSize = ArcFonts.Size(ArcTextStyle.Footnote);
            skipBtn.MinHeight = 28;
            skipBtn.Padding = new Thickness(10, 0, 10, 0);
            skipBtn.CornerRadius = new CornerRadius(10);
            ArcFocusRing.SetRadius(skipBtn, 10);
            AutomationProperties.SetHelpText(skipBtn, "Leaves this sentence as it is");
            skipBtn.Click += (_, _) => _check.Skip(captured);

            var row = new Grid
            {
                ColumnSpacing = 8,
                Padding = new Thickness(PanelUi.Edge, 2, 8, 2),
            };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            Grid.SetColumn(reasonView, 0);
            Grid.SetColumn(skipBtn, 1);
            row.Children.Add(reasonView);
            row.Children.Add(skipBtn);

            _correctionsStack.Children.Add(row);
        }
    }

    private void SetCheckingShimmer(bool active)
    {
        if (_checkingShimmer == active) return;
        _checkingShimmer = active;
        ArcMotion.AnimateShimmer(_checkingMark, active, lowOpacity: 0.45f);
    }

    private void SetDiffShimmer(bool active)
    {
        if (_diffShimmer == active) return;
        _diffShimmer = active;
        ArcMotion.AnimateShimmer(_diffText, active, lowOpacity: 0.55f);
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _noMistakesText.Foreground = ArcTheme.ForegroundBrush(theme);
        _checkingMark.Foreground = ArcTheme.SecondaryBrush(theme);
    }
}

/// <summary>
/// Stack of compared model answers below the primary answer, followed by "Choose the models".
/// Ported 1:1 from LegatoMac/Panel/Parts/PanelFooter.swift ComparedAnswers.
/// </summary>
public sealed class ComparedAnswers : UserControl
{
    private readonly DeskModel _app;
    private readonly PanelModel _model;
    private readonly PanelBounds _bounds;
    private readonly StackPanel _stack;
    private readonly Dictionary<PanelAnswer, AnswerBox> _boxes = new();
    private readonly Button _chooseButton;

    public IEnumerable<AnswerBox> ActiveBoxes => _boxes.Values;

    public ComparedAnswers(DeskModel app, PanelModel model, PanelBounds bounds)
    {
        _app = app;
        _model = model;
        _bounds = bounds;

        _stack = new StackPanel { Orientation = Orientation.Vertical, Spacing = 0 };

        _chooseButton = new Button
        {
            Content = "Choose the models",
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            MinHeight = 28,
            Padding = new Thickness(10, 0, 10, 0),
            CornerRadius = new CornerRadius(10),
            Margin = new Thickness(8, 5, 8, 5),
            HorizontalAlignment = HorizontalAlignment.Left,
            UseSystemFocusVisuals = false,
        };
        PanelUi.ApplyStyle(_chooseButton, "ArcPlainButtonStyle");
        _chooseButton.FontSize = ArcFonts.Size(ArcTextStyle.Footnote);
        _chooseButton.MinHeight = 28;
        _chooseButton.Padding = new Thickness(10, 0, 10, 0);
        _chooseButton.CornerRadius = new CornerRadius(10);
        ArcFocusRing.SetRadius(_chooseButton, 10);
        _chooseButton.Click += (_, _) => _app.ShowSettings(SettingsPage.Compare);

        Content = _stack;
        IsTabStop = false;
        Refresh();
    }

    public void Refresh()
    {
        PanelWork.Answers? answers = _model.Work?.CurrentAnswers;
        if (!_model.Compares || answers is null || answers.Check is not null || answers.Others.Count == 0)
        {
            Visibility = Visibility.Collapsed;
            _stack.Children.Clear();
            _boxes.Clear();
            return;
        }

        Visibility = Visibility.Visible;

        bool structureChanged = _boxes.Count != answers.Others.Count ||
                                answers.Others.Any(a => !_boxes.ContainsKey(a));
        if (structureChanged)
        {
            _stack.Children.Clear();
            var nextMap = new Dictionary<PanelAnswer, AnswerBox>();
            foreach (PanelAnswer other in answers.Others)
            {
                if (!_boxes.TryGetValue(other, out AnswerBox? box))
                {
                    box = new AnswerBox(_app, _model, _bounds, other);
                }
                nextMap[other] = box;
                _stack.Children.Add(new Hairline());
                _stack.Children.Add(box);
            }
            _boxes.Clear();
            foreach (var kv in nextMap) _boxes[kv.Key] = kv.Value;

            _stack.Children.Add(new Hairline());
            _stack.Children.Add(_chooseButton);
        }

        foreach (AnswerBox box in _boxes.Values)
        {
            box.Refresh();
        }
    }
}
