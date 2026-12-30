#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.AppState;
using LegatoWin.Design;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Documents;
using Microsoft.UI.Xaml.Media;
using Windows.UI;

namespace LegatoWin.Settings;

/// <summary>
/// Full editor for a built-in or custom WritingAction: name, 48-icon SymbolGrid, instruction TextArea,
/// live Try it sandbox card (ActionRun), Replace vs Note choice, Duplicate, Reset to original, and Delete.
/// Ported 1:1 from LegatoMac/Settings/ActionEditor.swift.
/// </summary>
public sealed class ActionEditor : UserControl
{
    private const string DefaultSample =
        "Hi Tom, I just wanted to quickly check if you maybe had some time to look at the plan I sent last week? " +
        "We really need to order the tiles until Friday, otherwise the bathroom will not be ready before your parents come.";

    private readonly DeskModel _app;

    // Head controls
    private readonly Border _symbolButtonBorder;
    private readonly LegatoIcon _symbolIcon;
    private readonly Border _nameBorder;
    private readonly TextBox _nameBox;
    private readonly StackPanel _symbolGridHost;
    private bool _isPickingSymbol;
    private bool _nameFocused;

    // Instruction
    private readonly TextArea _instructionArea;
    private readonly TextBlock _translateHint;

    // Result
    private readonly ChoiceRow _replaceChoice;
    private readonly ChoiceRow _noteChoice;

    // Footer group (existing actions only)
    private readonly StackPanel _footerHost;

    // Live Try it sandbox
    private readonly TextArea _sampleArea;
    private readonly StackPanel _tryResultHost;
    private readonly Button _tryButton;
    private readonly TextBlock _staleNotice;
    private ActionRun? _run;
    private string? _triedInstruction;
    private bool _showChanges;

    private bool _suppressDraftSync;

    public ActionEditor(DeskModel app)
    {
        _app = app;
        WritingAction initial = CurrentAction;

        // --- 1. Head (Symbol button + Name box + expandable 48-icon SymbolGrid) ---
        _symbolIcon = new LegatoIcon(initial.Symbol, 22);
        _symbolButtonBorder = new Border
        {
            Width = 44,
            Height = 44,
            CornerRadius = new CornerRadius(ArcTheme.ControlRadius),
            BorderThickness = new Thickness(1),
            Child = _symbolIcon,
        };
        var symbolBtn = ArcUi.CreateButton(_symbolButtonBorder, ArcButtonKind.Quiet, () =>
        {
            _isPickingSymbol = !_isPickingSymbol;
            RebuildSymbolGrid();
            ApplyTheme();
        });
        ToolTipService.SetToolTip(symbolBtn, "Pick another symbol");
        AutomationProperties.SetName(symbolBtn, "Symbol");

        _nameBox = new TextBox
        {
            Text = initial.Name,
            PlaceholderText = "Name",
            FontFamily = ArcFonts.DisplayMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Title3),
            BorderThickness = new Thickness(0),
            Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
            Padding = new Thickness(12, 8, 12, 8),
            VerticalAlignment = VerticalAlignment.Center,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            UseSystemFocusVisuals = false,
        };
        FieldBox.StripInputChrome(_nameBox);
        AutomationProperties.SetName(_nameBox, "Name");
        _nameBox.GotFocus += (_, _) => { _nameFocused = true; ApplyTheme(); };
        _nameBox.LostFocus += (_, _) => { _nameFocused = false; ApplyTheme(); };
        _nameBox.TextChanged += (_, _) =>
        {
            if (_suppressDraftSync) return;
            UpdateDraft(a => a with { Name = _nameBox.Text });
        };

        _nameBorder = new Border
        {
            MinHeight = 44,
            CornerRadius = new CornerRadius(ArcTheme.ControlRadius),
            BorderThickness = new Thickness(1),
            Child = _nameBox,
        };

        var headRow = new Grid { ColumnSpacing = 10 };
        headRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        headRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        Grid.SetColumn(symbolBtn, 0);
        Grid.SetColumn(_nameBorder, 1);
        headRow.Children.Add(symbolBtn);
        headRow.Children.Add(_nameBorder);

        _symbolGridHost = new StackPanel();

        var headSection = new StackPanel { Spacing = 10 };
        headSection.Children.Add(headRow);
        headSection.Children.Add(_symbolGridHost);

        // --- 2. Instruction ---
        _instructionArea = new TextArea(
            label: "What the model must do",
            prompt: "Make the text sound like a short note to a friend. Keep each date and name.",
            text: initial.Instruction,
            minHeight: 96);
        _instructionArea.TextChanged += (_, text) =>
        {
            if (_suppressDraftSync) return;
            UpdateDraft(a => a with { Instruction = text });
            SyncTrySection();
        };

        _translateHint = new TextBlock
        {
            Text = $"{WritingAction.LanguageMark} stands for the language that you pick on the page Languages or in the panel.",
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            TextWrapping = TextWrapping.Wrap,
            Margin = new Thickness(4, 0, 4, 0),
            Visibility = initial.Builtin == ActionBuiltin.Translate ? Visibility.Visible : Visibility.Collapsed,
        };

        var instructionSection = new StackPanel { Spacing = 8 };
        instructionSection.Children.Add(ArcUi.CreateGroupLabel("What the model must do"));
        instructionSection.Children.Add(_instructionArea);
        instructionSection.Children.Add(_translateHint);

        // --- 3. Try it sandbox ---
        _sampleArea = new TextArea(
            label: "Sample text",
            prompt: "A text to try it on",
            text: DefaultSample,
            minHeight: 56);
        _sampleArea.TextChanged += (_, _) => SyncTryButtonState();

        _tryResultHost = new StackPanel();

        _tryButton = ArcUi.CreateButton("Try", ArcButtonKind.Secondary, OnTryOrStopClicked);
        _staleNotice = new TextBlock
        {
            Text = "You changed the words since this answer.",
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            VerticalAlignment = VerticalAlignment.Center,
            Visibility = Visibility.Collapsed,
        };

        var tryActions = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 12,
            VerticalAlignment = VerticalAlignment.Center,
        };
        tryActions.Children.Add(_tryButton);
        tryActions.Children.Add(_staleNotice);

        var trySection = new StackPanel { Spacing = 8 };
        trySection.Children.Add(ArcUi.CreateGroupLabel("Try it"));
        trySection.Children.Add(_sampleArea);
        trySection.Children.Add(_tryResultHost);
        trySection.Children.Add(tryActions);

        // --- 4. Result choice ---
        _replaceChoice = new ChoiceRow(
            "Replaces the text",
            "The answer takes the place of what you selected.",
            isPicked: initial.Result == ActionResult.Replace,
            onPick: () => UpdateDraft(a => a with { Result = ActionResult.Replace }));

        _noteChoice = new ChoiceRow(
            "Shows a note",
            "The answer says something about the text. The text stays.",
            isPicked: initial.Result == ActionResult.Note,
            onPick: () => UpdateDraft(a => a with { Result = ActionResult.Note }));

        var resultGroup = new RowGroup { Title = "What it does with the text" };
        resultGroup.AddRow(_replaceChoice);
        resultGroup.AddRow(_noteChoice);

        // --- 5. Footer actions (Duplicate / Reset / Delete) ---
        _footerHost = new StackPanel();

        var body = new SettingsPageBody();
        body.Add(headSection);
        body.Add(instructionSection);
        body.Add(trySection);
        body.Add(resultGroup);
        body.Add(_footerHost);

        Content = body;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) =>
        {
            ApplyTheme();
            RebuildSymbolGrid();
            SyncTrySection();
        };

        ApplyTheme();
        SyncFromDraft();
        SyncTrySection();
    }

    private WritingAction CurrentAction =>
        _app.Draft.Action ?? WritingAction.Create(string.Empty, string.Empty);

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _app.Draft.Changed += OnDraftChanged;
        SyncFromDraft();
        if (string.IsNullOrEmpty(CurrentAction.Name))
        {
            DispatcherQueue?.TryEnqueue(() => _nameBox.Focus(FocusState.Programmatic));
        }
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _app.Draft.Changed -= OnDraftChanged;
        if (_run is not null)
        {
            _run.StateChanged -= OnRunStateChanged;
            _run.Dispose();
            _run = null;
        }
    }

    private void OnDraftChanged()
    {
        DispatcherQueue?.TryEnqueue(SyncFromDraft);
    }

    private void UpdateDraft(Func<WritingAction, WritingAction> mutate)
    {
        if (_app.Draft.Action is not { } current) return;
        _app.Draft.Action = mutate(current);
    }

    private void SyncFromDraft()
    {
        WritingAction action = CurrentAction;
        _suppressDraftSync = true;
        try
        {
            _symbolIcon.Symbol = action.Symbol;
            if (_nameBox.Text != action.Name) _nameBox.Text = action.Name;
            if (_instructionArea.Text != action.Instruction) _instructionArea.Text = action.Instruction;
            _translateHint.Visibility = action.Builtin == ActionBuiltin.Translate ? Visibility.Visible : Visibility.Collapsed;
            _replaceChoice.IsPicked = action.Result == ActionResult.Replace;
            _noteChoice.IsPicked = action.Result == ActionResult.Note;
        }
        finally
        {
            _suppressDraftSync = false;
        }

        ApplyTheme();
        RebuildFooter(action);
        SyncTryButtonState();
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        WritingAction action = CurrentAction;

        _symbolIcon.Foreground = action.Tone.ToArcTone().ColorBrush(theme);
        _symbolButtonBorder.Background = ArcTheme.SurfaceBrush(theme);
        _symbolButtonBorder.BorderBrush = _isPickingSymbol
            ? ArcTheme.BorderStrongBrush(theme)
            : ArcTheme.BorderBrush(theme);

        _nameBorder.Background = ArcTheme.SurfaceBrush(theme);
        _nameBorder.BorderBrush = _nameFocused
            ? ArcTheme.FocusBrush(theme)
            : ArcTheme.BorderBrush(theme);
        _nameBox.Foreground = ArcTheme.ForegroundBrush(theme);
        _nameBox.PlaceholderForeground = ArcTheme.TertiaryBrush(theme);

        _translateHint.Foreground = ArcTheme.SecondaryBrush(theme);
        _staleNotice.Foreground = ArcTheme.SecondaryBrush(theme);
    }

    private void RebuildSymbolGrid()
    {
        _symbolGridHost.Children.Clear();
        if (!_isPickingSymbol) return;

        ElementTheme theme = ActualTheme;
        string picked = CurrentAction.Symbol;

        var flow = new FlowPanel
        {
            HorizontalSpacing = 4,
            VerticalSpacing = 4,
        };

        foreach (string symbol in ActionTemplates.Symbols)
        {
            string captured = symbol;
            bool isPicked = captured == picked;

            var icon = new LegatoIcon(captured, 19)
            {
                Foreground = isPicked ? ArcTheme.BackgroundBrush(theme) : ArcTheme.ForegroundBrush(theme),
            };

            var cell = new Border
            {
                Width = 38,
                Height = 36,
                CornerRadius = new CornerRadius(ArcTheme.WellRadius),
                Background = isPicked
                    ? ArcTheme.ForegroundBrush(theme)
                    : new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
                Child = icon,
            };

            var btn = ArcUi.CreateButton(cell, ArcButtonKind.Quiet, () =>
            {
                UpdateDraft(a => a with { Symbol = captured });
                _isPickingSymbol = false;
                RebuildSymbolGrid();
                ApplyTheme();
                _symbolIcon.DrawIn();
            });
            btn.CornerRadius = new CornerRadius(ArcTheme.WellRadius);
            GlideArea.SetTrack(btn, true);
            AutomationProperties.SetName(btn, captured);
            flow.Children.Add(btn);
        }

        var glide = new GlideArea
        {
            Radius = ArcTheme.WellRadius,
            Padding = new Thickness(10),
            Children = { flow },
        };

        _symbolGridHost.Children.Add(ArcUi.CreateCard(glide, ArcTheme.CardRadius));
    }

    private void RebuildFooter(WritingAction action)
    {
        _footerHost.Children.Clear();
        bool exists = _app.Settings.Actions.Any(a => a.Id == action.Id);
        if (!exists) return;

        var group = new RowGroup();

        var duplicateBtn = ArcUi.CreateButtonRow("Duplicate", "plus.square.on.square", () =>
        {
            WritingAction? copy = null;
            _app.Store.Update(s =>
            {
                var (updated, created) = s.DuplicateAction(action.Id);
                copy = created;
                return updated;
            });
            if (copy is not null)
            {
                _app.Draft.Open(copy);
            }
        });
        duplicateBtn.IsEnabled = !_app.Draft.IsChanged;
        group.AddRow(duplicateBtn);

        if (action.Original is { } original)
        {
            group.AddRow(ArcUi.CreateButtonRow("Reset to the original", "arrow.counterclockwise", () =>
            {
                _app.Draft.Action = original;
            }));
        }

        if (action.Builtin is null)
        {
            group.AddRow(ArcUi.CreateButtonRow("Delete", "trash", () => _ = ConfirmDeleteAsync(action), isDanger: true));
        }

        _footerHost.Children.Add(group);
    }

    private async Task ConfirmDeleteAsync(WritingAction action)
    {
        ContentDialogResult res = await ArcUi.ShowConfirmDialogAsync(
            XamlRoot,
            $"Delete “{action.ShownName}”?",
            "This action will be removed permanently.",
            primaryText: "Delete",
            closeText: "Cancel",
            isDanger: true);

        if (res == ContentDialogResult.Primary)
        {
            _app.Store.Update(s => s.RemoveAction(action.Id));
            _app.Draft.Discard();
        }
    }

    // -------------------------------------------------------------------------
    // Live "Try it" Sandbox
    // -------------------------------------------------------------------------

    private void OnTryOrStopClicked()
    {
        if (_run?.IsWorking == true)
        {
            _run.Stop();
            return;
        }

        WritingAction action = CurrentAction;
        if (string.IsNullOrWhiteSpace(action.Instruction) || string.IsNullOrWhiteSpace(_sampleArea.Text))
            return;

        if (_run is null)
        {
            _run = new ActionRun(_app.Engine);
            _run.StateChanged += OnRunStateChanged;
        }

        _triedInstruction = action.Instruction;
        _showChanges = false;
        _ = _run.StartAsync(action, _sampleArea.Text);
    }

    private void OnRunStateChanged()
    {
        DispatcherQueue?.TryEnqueue(SyncTrySection);
    }

    private void SyncTryButtonState()
    {
        WritingAction action = CurrentAction;
        bool isWorking = _run?.IsWorking == true;
        bool isOld = _triedInstruction is not null && _triedInstruction != action.Instruction;

        _tryButton.Content = isWorking ? "Stop" : (_triedInstruction is null ? "Try" : "Try again");
        _tryButton.IsEnabled = isWorking ||
                               (!string.IsNullOrWhiteSpace(action.Instruction) && !string.IsNullOrWhiteSpace(_sampleArea.Text));
        _staleNotice.Visibility = isOld ? Visibility.Visible : Visibility.Collapsed;
    }

    private void SyncTrySection()
    {
        SyncTryButtonState();
        _tryResultHost.Children.Clear();

        if (_run is null || _run.Phase.Kind == ActionRunPhaseKind.Idle) return;

        ElementTheme theme = ActualTheme;
        bool isOld = _triedInstruction is not null && _triedInstruction != CurrentAction.Instruction;

        if (_run.Problem is { } problem)
        {
            var actions = problem.IsFixedInApp()
                ? new UIElement[] { new PageLink("Open Model", SettingsPage.Model, _app) }
                : [];
            _tryResultHost.Children.Add(new HintCard($"{problem.Title()}. {problem.Advice()}", actions));
            return;
        }

        var inner = new StackPanel
        {
            Spacing = 10,
            Padding = new Thickness(14),
        };

        // Top bar when done with diff toggle & copy button
        if (!_run.IsWorking && !string.IsNullOrEmpty(_run.Answer))
        {
            var headerGrid = new Grid { ColumnSpacing = 8 };
            headerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            headerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            if (_run.Changes.Count > 0)
            {
                var mode = new ArcSegments();
                mode.SetItems(("text", "Answer"), ("changes", "Changes"));
                mode.SelectedId = _showChanges ? "changes" : "text";
                mode.SelectionChanged += (_, item) =>
                {
                    _showChanges = item.Id == "changes";
                    SyncTrySection();
                };
                Grid.SetColumn(mode, 0);
                headerGrid.Children.Add(mode);
            }
            else
            {
                var label = new TextBlock
                {
                    Text = "Answer",
                    FontFamily = ArcFonts.UiMedium,
                    FontWeight = FontWeights.Medium,
                    FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
                    Foreground = ArcTheme.SecondaryBrush(theme),
                    VerticalAlignment = VerticalAlignment.Center,
                };
                Grid.SetColumn(label, 0);
                headerGrid.Children.Add(label);
            }

            var copyBtn = new CopyButton { Text = _run.Answer, Label = "Copy answer" };
            Grid.SetColumn(copyBtn, 1);
            headerGrid.Children.Add(copyBtn);
            inner.Children.Add(headerGrid);
        }

        if (_run.IsWorking && string.IsNullOrEmpty(_run.Answer))
        {
            inner.Children.Add(new WaitLines());
        }
        else if (_showChanges && _run.Changes.Count > 0)
        {
            inner.Children.Add(BuildDiffTextBlock(_run.Changes, theme));
        }
        else
        {
            inner.Children.Add(new TextBlock
            {
                Text = _run.Answer,
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(ArcTextStyle.Callout),
                Foreground = ArcTheme.ForegroundBrush(theme),
                TextWrapping = TextWrapping.Wrap,
                IsTextSelectionEnabled = true,
                LineHeight = 20,
            });
        }

        var card = ArcUi.CreateCard(inner, ArcTheme.CardRadius);
        card.Opacity = isOld ? 0.55 : 1.0;
        _tryResultHost.Children.Add(card);
    }

    private static TextBlock BuildDiffTextBlock(IReadOnlyList<DiffPiece> pieces, ElementTheme theme)
    {
        var tb = new TextBlock
        {
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            TextWrapping = TextWrapping.Wrap,
            IsTextSelectionEnabled = true,
            LineHeight = 20,
        };

        foreach (DiffPiece piece in pieces)
        {
            var run = new Run { Text = piece.Text };
            switch (piece.Change)
            {
                case DiffChange.Added:
                    run.Foreground = ArcTheme.SuccessBrush(theme);
                    run.FontWeight = FontWeights.Medium;
                    break;
                case DiffChange.Removed:
                    run.Foreground = ArcTheme.DangerBrush(theme);
                    run.TextDecorations = global::Windows.UI.Text.TextDecorations.Strikethrough;
                    break;
                default:
                    run.Foreground = ArcTheme.ForegroundBrush(theme);
                    break;
            }
            tb.Inlines.Add(run);
        }
        return tb;
    }
}
