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
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Windows.System;
using Windows.UI;

namespace LegatoWin.Settings;

/// <summary>
/// Radio mark + title + single-line/wrapping detail row used to pick a model source.
/// Ported 1:1 from LegatoMac/Settings/ModelPage.swift SourceButton.
/// </summary>
public sealed class SourceButton : UserControl
{
    private readonly Button _button;
    private readonly Border _chrome;
    private readonly RadioMark _radio;
    private readonly TextBlock _titleText;
    private readonly TextBlock _detailText;
    private ArcTone _tone;
    private bool _isHovered;
    private bool _isPressed;

    public bool IsPicked
    {
        get => _radio.IsPicked;
        set => _radio.IsPicked = value;
    }

    public string Title
    {
        get => _titleText.Text;
        set
        {
            _titleText.Text = value;
            AutomationProperties.SetName(_button, value);
        }
    }

    public string Detail
    {
        get => _detailText.Text;
        set => _detailText.Text = value;
    }

    public ArcTone Tone
    {
        get => _tone;
        set
        {
            _tone = value;
            ApplyTheme();
        }
    }

    public SourceButton(string title, string detail, bool isPicked, Action onPick, ArcTone tone = ArcTone.Neutral)
    {
        _tone = tone;
        _radio = new RadioMark
        {
            IsPicked = isPicked,
            VerticalAlignment = VerticalAlignment.Top,
            Margin = new Thickness(0, 2, 0, 0),
        };

        _titleText = new TextBlock
        {
            Text = title,
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            TextWrapping = TextWrapping.Wrap,
        };

        _detailText = new TextBlock
        {
            Text = detail,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            TextWrapping = TextWrapping.Wrap,
        };

        var words = new StackPanel
        {
            Spacing = 2,
            VerticalAlignment = VerticalAlignment.Center,
        };
        words.Children.Add(_titleText);
        words.Children.Add(_detailText);

        var grid = new Grid { ColumnSpacing = 10 };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        Grid.SetColumn(_radio, 0);
        Grid.SetColumn(words, 1);
        grid.Children.Add(_radio);
        grid.Children.Add(words);

        _chrome = new Border
        {
            Padding = new Thickness(14, 10, 8, 10),
            Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
            Child = grid,
        };

        _button = new Button
        {
            Content = _chrome,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            HorizontalContentAlignment = HorizontalAlignment.Stretch,
            UseSystemFocusVisuals = false,
        };
        ArcUi.ApplyButtonStyle(_button, ArcButtonKind.Quiet);
        ArcFocusRing.SetRadius(_button, ArcTheme.ControlRadius);
        AutomationProperties.SetName(_button, title);

        _button.Click += (_, _) => onPick();
        _button.PointerEntered += (_, _) => { _isHovered = true; ApplyTheme(); };
        _button.PointerExited += (_, _) => { _isHovered = false; _isPressed = false; ApplyTheme(); };
        _button.PointerPressed += (_, _) => { _isPressed = true; ApplyTheme(); };
        _button.PointerReleased += (_, _) => { _isPressed = false; ApplyTheme(); };

        Content = _button;
        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _titleText.Foreground = ArcTheme.ForegroundBrush(theme);
        _detailText.Foreground = _tone == ArcTone.Neutral
            ? ArcTheme.SecondaryBrush(theme)
            : ArcTheme.ToneColorBrush(_tone, theme);

        if (_isPressed)
            _chrome.Background = ArcTheme.PressedBrush(theme);
        else if (_isHovered)
            _chrome.Background = ArcTheme.HoverBrush(theme);
        else
            _chrome.Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
    }
}

/// <summary>
/// Live provider model picker row fetching available models via IWritingEngine.ModelsOfAsync.
/// Ported 1:1 from LegatoMac/Settings/ModelPage.swift ModelMenuRow.
/// </summary>
public sealed class ModelMenuRow : UserControl
{
    private readonly DeskModel _app;
    private readonly Provider _provider;
    private readonly bool _isCheck;
    private readonly string _title;
    private readonly string? _detail;

    private readonly StackPanel _root;
    private readonly SettingRow _row;
    private readonly SelectField _selectField;
    private readonly Grid _problemRow;
    private readonly ProblemLine _problemLine;

    private IReadOnlyList<ModelInfo> _models = [];
    private WritingProblem? _problem;
    private CancellationTokenSource? _loadCts;

    public ModelMenuRow(DeskModel app, string title, Provider provider, bool isCheck, string? detail = null)
    {
        _app = app;
        _title = title;
        _provider = provider;
        _isCheck = isCheck;
        _detail = detail;

        _selectField = new SelectField
        {
            Title = title,
            SearchPrompt = "Find a model",
            GroupsProvider = BuildGroups,
        };

        _row = new SettingRow(title, detail, _selectField);

        _problemLine = new ProblemLine { Tone = ArcTone.Warning };
        var retryButton = ArcUi.CreateButton("Try again", ArcButtonKind.Secondary, () => _ = LoadAsync());

        _problemRow = new Grid
        {
            ColumnSpacing = 12,
            Padding = new Thickness(14, 0, 14, 14),
            Visibility = Visibility.Collapsed,
        };
        _problemRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        _problemRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(_problemLine, 0);
        Grid.SetColumn(retryButton, 1);
        _problemRow.Children.Add(_problemLine);
        _problemRow.Children.Add(retryButton);

        _root = new StackPanel { Spacing = 0 };
        _root.Children.Add(_row);
        _root.Children.Add(_problemRow);

        Content = _root;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;

        UpdateDisplay();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged += OnAppStateChanged;
        _ = LoadAsync();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged -= OnAppStateChanged;
        CancelLoad();
    }

    private void OnAppStateChanged()
    {
        DispatcherQueue?.TryEnqueue(UpdateDisplay);
    }

    public async Task ReloadAsync() => await LoadAsync();

    private string? PickedId
    {
        get
        {
            ModelChoice choice = _app.Settings.ChoiceFor(_provider);
            return _isCheck ? choice.Check : choice.Rewrite;
        }
    }

    private void Pick(string? id)
    {
        _app.SetModel(id, _isCheck, _provider);
        // One computer has one model in it, so a check uses the same one.
        if (_provider == Provider.Portato)
        {
            _app.SetModel(id, isCheck: true, _provider);
        }
        UpdateDisplay();
    }

    private ModelInfo? StandardModel =>
        _models.FirstOrDefault(m => _isCheck ? m.IsDefaultForChecks : m.IsDefaultForRewrites);

    private string FormatModel(ModelInfo model) =>
        string.IsNullOrEmpty(model.Build) ? model.Name : $"{model.Name}, {model.Build}";

    private string ResolveName(string? id, ModelInfo? standard)
    {
        if (string.IsNullOrEmpty(id))
        {
            return _provider == Provider.Portato
                ? "The one that runs there"
                : standard?.Name ?? "Default";
        }

        ModelInfo? found = _models.FirstOrDefault(m => m.Id == id);
        if (found is not null) return FormatModel(found);

        AnswerSource? source = _app.Engine.SourceOf(new EnginePick(_provider, id), _isCheck);
        return source?.Model ?? id;
    }

    private IReadOnlyList<MenuGroup> BuildGroups()
    {
        string? picked = PickedId;
        ModelInfo? standard = StandardModel;

        var first = new MenuRow(
            id: string.Empty,
            title: _provider == Provider.Portato ? "The one that runs there" : "Default",
            pick: () => Pick(null))
        {
            Note = standard?.Name,
            IsPicked = picked is null,
        };

        var rows = new List<MenuRow>();
        foreach (ModelInfo model in _models)
        {
            string modelId = model.Id;
            rows.Add(new MenuRow(modelId, FormatModel(model), () => Pick(modelId))
            {
                Note = string.IsNullOrEmpty(model.Detail) ? null : model.Detail,
                IsPicked = modelId == picked,
            });
        }

        if (picked is not null && !_models.Any(m => m.Id == picked))
        {
            rows.Add(new MenuRow(picked, ResolveName(picked, null), () => { }) { IsPicked = true });
        }

        return [new MenuGroup([first]), new MenuGroup(rows)];
    }

    private void UpdateDisplay()
    {
        _selectField.Value = ResolveName(PickedId, StandardModel);
        if (_problem is not null)
        {
            _problemLine.Text = $"{_problem.Title()}. {_problem.Advice()}";
            _problemRow.Visibility = Visibility.Visible;
        }
        else
        {
            _problemRow.Visibility = Visibility.Collapsed;
        }
    }

    private async Task LoadAsync()
    {
        CancelLoad();
        var cts = new CancellationTokenSource();
        _loadCts = cts;

        try
        {
            IReadOnlyList<ModelInfo> list = await _app.Engine.ModelsOfAsync(_provider, cts.Token);
            if (cts.IsCancellationRequested) return;
            _models = list;
            _problem = null;
            DispatcherQueue?.TryEnqueue(UpdateDisplay);
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception ex)
        {
            if (cts.IsCancellationRequested) return;
            WritingProblem now = WritingProblem.FromException(ex);
            _problem = now.IsOnThisDevice || now.Kind == WritingProblemKind.NotSetUp ? null : now;
            DispatcherQueue?.TryEnqueue(UpdateDisplay);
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
}

/// <summary>
/// Expandable cloud API provider row for Claude, OpenAI, and Gemini.
/// Includes KeyForm (password input, live validation, Engine.TestKeyAsync), SavedKeyRow (Test / Change / Remove),
/// Rewrite & Check ModelMenuRows, and Consent status row.
/// Ported 1:1 from LegatoMac/Settings/CompanyRow.swift.
/// </summary>
public sealed class CompanyRow : UserControl
{
    private readonly DeskModel _app;
    private readonly Provider _provider;
    private readonly Action _onToggle;
    private readonly Func<Task> _onAskConsent;

    private readonly StackPanel _root;
    private readonly SourceButton _sourceButton;
    private readonly TextBlock _toggleLabel;
    private readonly MenuChevron _chevron;
    private readonly Button _toggleButton;
    private readonly StackPanel _detailsHost;

    private bool _isOpen;
    private bool _isChangingKey;
    private bool _lastHasKey;
    private bool _lastAllowed;
    private string? _savedKeyWarning;

    public bool IsOpen
    {
        get => _isOpen;
        set
        {
            if (_isOpen == value) return;
            _isOpen = value;
            _chevron.IsOpen = value;
            if (!value) _isChangingKey = false;
            RebuildDetails();
        }
    }

    public CompanyRow(DeskModel app, Provider provider, bool isOpen, Action onToggle, Func<Task> onAskConsent)
    {
        _app = app;
        _provider = provider;
        _isOpen = isOpen;
        _onToggle = onToggle;
        _onAskConsent = onAskConsent;

        _sourceButton = new SourceButton(provider.DisplayName(), string.Empty, false, OnPickSource);

        _toggleLabel = new TextBlock
        {
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            VerticalAlignment = VerticalAlignment.Center,
        };
        _chevron = new MenuChevron { IsOpen = isOpen };

        var toggleContent = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 6,
            VerticalAlignment = VerticalAlignment.Center,
        };
        toggleContent.Children.Add(_toggleLabel);
        toggleContent.Children.Add(_chevron);

        _toggleButton = ArcUi.CreateButton(toggleContent, ArcButtonKind.Plain, () => _onToggle());
        _toggleButton.VerticalAlignment = VerticalAlignment.Center;

        var headerGrid = new Grid
        {
            ColumnSpacing = 4,
            Padding = new Thickness(0, 0, 6, 0),
        };
        headerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        headerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(_sourceButton, 0);
        Grid.SetColumn(_toggleButton, 1);
        headerGrid.Children.Add(_sourceButton);
        headerGrid.Children.Add(_toggleButton);

        _detailsHost = new StackPanel { Spacing = 0 };

        _root = new StackPanel { Spacing = 0 };
        _root.Children.Add(headerGrid);
        _root.Children.Add(_detailsHost);

        Content = _root;
        ActualThemeChanged += (_, _) => SyncHeader();
        _lastHasKey = _app.Keys.HasKey(_provider);
        _lastAllowed = _app.IsAllowed(_provider);
        SyncHeader();
        RebuildDetails();
    }

    public void Refresh()
    {
        SyncHeader();
        bool hasKey = _app.Keys.HasKey(_provider);
        bool allowed = _app.IsAllowed(_provider);
        if (hasKey != _lastHasKey || allowed != _lastAllowed)
        {
            _lastHasKey = hasKey;
            _lastAllowed = allowed;
            if (_isOpen)
            {
                RebuildDetails();
            }
        }
    }

    private void OnPickSource()
    {
        if (!_app.Keys.HasKey(_provider))
        {
            _onToggle();
        }
        else if (_app.IsAllowed(_provider))
        {
            _app.Pick(ModelSource.Company(_provider));
        }
        else
        {
            _ = _onAskConsent();
        }
    }

    private void SyncHeader()
    {
        bool hasKey = _app.Keys.HasKey(_provider);
        bool isPicked = _app.Source == ModelSource.Company(_provider);
        bool isAllowed = _app.IsAllowed(_provider);

        _sourceButton.IsPicked = isPicked;
        if (!hasKey)
        {
            _sourceButton.Detail = "Needs a key";
            _sourceButton.Tone = isPicked ? ArcTone.Warning : ArcTone.Neutral;
        }
        else if (isAllowed)
        {
            _sourceButton.Detail = "Key saved";
            _sourceButton.Tone = ArcTone.Neutral;
        }
        else
        {
            _sourceButton.Detail = "Waits for your OK";
            _sourceButton.Tone = ArcTone.Warning;
        }

        _toggleLabel.Text = hasKey ? "Details" : "Add a key";
        AutomationProperties.SetName(
            _toggleButton,
            hasKey ? $"Details of {_provider.DisplayName()}" : $"Add a key of {_provider.DisplayName()}");
    }

    private void RebuildDetails()
    {
        _detailsHost.Children.Clear();
        if (!_isOpen) return;

        ElementTheme theme = ActualTheme;
        _detailsHost.Children.Add(RowGroup.CreateRowLine(theme));

        bool hasKey = _app.Keys.HasKey(_provider);
        if (hasKey && !_isChangingKey)
        {
            _detailsHost.Children.Add(new SavedKeyRow(
                _app,
                _provider,
                _savedKeyWarning,
                onClearWarning: () => _savedKeyWarning = null,
                onChange: () =>
                {
                    _isChangingKey = true;
                    RebuildDetails();
                },
                onRemoved: () =>
                {
                    _savedKeyWarning = null;
                    _isChangingKey = false;
                    SyncHeader();
                    RebuildDetails();
                }));

            _detailsHost.Children.Add(RowGroup.CreateRowLine(theme));
            _detailsHost.Children.Add(new ModelMenuRow(_app, "Model for answers", _provider, isCheck: false));

            _detailsHost.Children.Add(RowGroup.CreateRowLine(theme));
            _detailsHost.Children.Add(new ModelMenuRow(
                _app,
                "Model for Check",
                _provider,
                isCheck: true,
                detail: "It reads each sentence, so a fast model fits."));

            _detailsHost.Children.Add(RowGroup.CreateRowLine(theme));
            bool allowed = _app.IsAllowed(_provider);
            var consentButton = ArcUi.CreateButton(
                allowed ? "Look or change" : "Allow",
                ArcButtonKind.Secondary,
                async () =>
                {
                    await ConsentDialog.ShowAsync(XamlRoot, _app, _provider);
                    SyncHeader();
                    RebuildDetails();
                });

            _detailsHost.Children.Add(new SettingRow(
                $"What {_provider.Company()} gets",
                allowed
                    ? "You allowed it to get the texts that you work on."
                    : "It gets no text before you allow it.",
                consentButton));
        }
        else
        {
            var form = new KeyForm(
                _app,
                _provider,
                onCancel: _isChangingKey
                    ? () =>
                    {
                        _isChangingKey = false;
                        RebuildDetails();
                    }
                    : null,
                onSaved: note =>
                {
                    _savedKeyWarning = note;
                    bool wasChanging = _isChangingKey;
                    _isChangingKey = false;
                    SyncHeader();
                    RebuildDetails();
                    if (!wasChanging)
                    {
                        if (_app.IsAllowed(_provider))
                        {
                            _app.Pick(ModelSource.Company(_provider));
                        }
                        else
                        {
                            _ = _onAskConsent();
                        }
                    }
                });
            _detailsHost.Children.Add(new RowDetails(form));
        }
    }
}

/// <summary>
/// Saved API key row with live Test, Change, and confirmation-guarded Remove actions.
/// </summary>
internal sealed class SavedKeyRow : UserControl
{
    private readonly DeskModel _app;
    private readonly Provider _provider;
    private readonly Action _onClearWarning;
    private readonly Action _onRemoved;

    private readonly Button _testButton;
    private readonly StackPanel _statusHost;
    private string? _warning;
    private KeyAnswer? _answer;
    private bool _isTesting;

    public SavedKeyRow(
        DeskModel app,
        Provider provider,
        string? initialWarning,
        Action onClearWarning,
        Action onChange,
        Action onRemoved)
    {
        _app = app;
        _provider = provider;
        _warning = initialWarning;
        _onClearWarning = onClearWarning;
        _onRemoved = onRemoved;

        _testButton = ArcUi.CreateButton("Test", ArcButtonKind.Secondary, () => _ = TestAsync());
        var changeButton = ArcUi.CreateButton("Change", ArcButtonKind.Plain, onChange);
        var removeButton = ArcUi.CreateButton("Remove", ArcButtonKind.Plain, () => _ = ConfirmRemoveAsync());

        var actions = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 4,
        };
        actions.Children.Add(_testButton);
        actions.Children.Add(changeButton);
        actions.Children.Add(removeButton);

        var row = new SettingRow("API key", "Stored in Windows Credential Manager.", actions);

        _statusHost = new StackPanel
        {
            Padding = new Thickness(14, 0, 14, 14),
            Visibility = Visibility.Collapsed,
        };

        var root = new StackPanel { Spacing = 0 };
        root.Children.Add(row);
        root.Children.Add(_statusHost);

        Content = root;
        ActualThemeChanged += (_, _) => RenderStatus();
        RenderStatus();
    }

    private async Task TestAsync()
    {
        if (_isTesting) return;
        _isTesting = true;
        _answer = null;
        _warning = null;
        _onClearWarning();
        _testButton.IsEnabled = false;
        _testButton.Content = "Testing…";
        RenderStatus();

        try
        {
            string? key = _app.Keys.ReadKey(_provider);
            if (string.IsNullOrEmpty(key))
            {
                _answer = new KeyAnswer(
                    false,
                    RefusedMessage: "Windows did not give the key to Legato. Enter the key again.");
            }
            else
            {
                _answer = await KeyAnswer.AskAsync(_app.Engine, key, _provider, isSaved: true);
            }
        }
        finally
        {
            _isTesting = false;
            _testButton.IsEnabled = true;
            _testButton.Content = "Test";
            RenderStatus();
        }
    }

    private async Task ConfirmRemoveAsync()
    {
        ContentDialogResult res = await ArcUi.ShowConfirmDialogAsync(
            XamlRoot,
            $"Remove the key of {_provider.DisplayName()}?",
            $"Legato forgets it. It still works until you delete it on the website of {_provider.Company()}.",
            primaryText: "Remove",
            closeText: "Cancel",
            isDanger: true);

        if (res == ContentDialogResult.Primary)
        {
            _app.RemoveKey(_provider);
            _onRemoved();
        }
    }

    private void RenderStatus()
    {
        _statusHost.Children.Clear();
        ElementTheme theme = ActualTheme;

        if (_answer is { IsGood: false, RefusedMessage: { } refused })
        {
            _statusHost.Children.Add(new ProblemLine { Text = refused, Tone = ArcTone.Danger });
            _statusHost.Visibility = Visibility.Visible;
        }
        else if ((_answer?.Note ?? _warning) is { } warnText)
        {
            _statusHost.Children.Add(new ProblemLine { Text = warnText, Tone = ArcTone.Warning });
            _statusHost.Visibility = Visibility.Visible;
        }
        else if (_answer is { IsGood: true })
        {
            var check = new DrawnCheck { Size = 18 };
            var msg = new TextBlock
            {
                Text = $"{_provider.DisplayName()} took the key.",
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
                Foreground = ArcTheme.SuccessBrush(theme),
                VerticalAlignment = VerticalAlignment.Center,
            };
            var okRow = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Spacing = 8,
                VerticalAlignment = VerticalAlignment.Center,
            };
            okRow.Children.Add(check);
            okRow.Children.Add(msg);
            _statusHost.Children.Add(okRow);
            _statusHost.Visibility = Visibility.Visible;
        }
        else
        {
            _statusHost.Visibility = Visibility.Collapsed;
        }
    }
}

/// <summary>
/// API key entry form with show/hide eye toggle, live prefix validation, live Engine.TestKeyAsync check,
/// and shake animation on refusal.
/// </summary>
public sealed class KeyForm : UserControl
{
    private readonly DeskModel _app;
    private readonly Provider _provider;
    private readonly Action<string?> _onSaved;

    private readonly PasswordBox _passwordBox;
    private readonly TextBox _plainBox;
    private readonly FieldBox _fieldBox;
    private readonly Button _eyeButton;
    private readonly LegatoIcon _eyeIcon;
    private readonly StackPanel _feedbackHost;
    private readonly Button _saveButton;

    private string _draft = string.Empty;
    private bool _isShown;
    private bool _isTesting;
    private string? _problem;
    private CancellationTokenSource? _testCts;

    public KeyForm(DeskModel app, Provider provider, Action? onCancel, Action<string?> onSaved)
    {
        _app = app;
        _provider = provider;
        _onSaved = onSaved;

        var intro = new TextBlock
        {
            Text = $"A key lets Legato use {provider.DisplayName()} on your account. " +
                   (provider == Provider.Gemini
                       ? "Google has free and paid keys."
                       : $"You pay {provider.Company()} for what you use."),
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            TextWrapping = TextWrapping.Wrap,
        };

        _passwordBox = FieldBox.CreatePlainPasswordBox("API key", $"API key of {provider.DisplayName()}");
        _plainBox = FieldBox.CreatePlainTextBox("API key", $"API key of {provider.DisplayName()}", isCode: true);

        _passwordBox.PasswordChanged += (_, _) =>
        {
            if (!_isShown) OnDraftChanged(_passwordBox.Password);
        };
        _plainBox.TextChanged += (_, _) =>
        {
            if (_isShown) OnDraftChanged(_plainBox.Text);
        };
        _passwordBox.KeyDown += (_, e) => { if (e.Key == VirtualKey.Enter) { e.Handled = true; _ = SaveAsync(); } };
        _plainBox.KeyDown += (_, e) => { if (e.Key == VirtualKey.Enter) { e.Handled = true; _ = SaveAsync(); } };

        _eyeIcon = new LegatoIcon("eye", 15);
        _eyeButton = ArcUi.CreateButton(_eyeIcon, ArcButtonKind.Plain, ToggleVisibility);
        _eyeButton.Width = ArcTheme.Reach;
        _eyeButton.Height = ArcTheme.Reach;
        _eyeButton.MinWidth = ArcTheme.Reach;
        _eyeButton.MinHeight = ArcTheme.Reach;
        _eyeButton.Padding = new Thickness(0);
        AutomationProperties.SetName(_eyeButton, "Show the key");

        _fieldBox = new FieldBox(_passwordBox, _eyeButton);

        _feedbackHost = new StackPanel();

        _saveButton = ArcUi.CreateButton("Save the key", ArcButtonKind.Primary, () => _ = SaveAsync());
        _saveButton.IsEnabled = false;

        var leftButtons = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
        };
        leftButtons.Children.Add(_saveButton);
        if (onCancel is not null)
        {
            leftButtons.Children.Add(ArcUi.CreateButton("Cancel", ArcButtonKind.Secondary, onCancel));
        }

        var footerGrid = new Grid { ColumnSpacing = 8 };
        footerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        footerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(leftButtons, 0);
        footerGrid.Children.Add(leftButtons);

        if (provider.KeyPage() is { } keyUri)
        {
            var linkContent = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Spacing = 6,
                VerticalAlignment = VerticalAlignment.Center,
            };
            linkContent.Children.Add(new TextBlock
            {
                Text = $"Get a key from {provider.Company()}",
                FontFamily = ArcFonts.UiMedium,
                FontWeight = FontWeights.Medium,
                FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            });
            linkContent.Children.Add(new LegatoIcon("arrow.up.right", 13));

            var getKeyBtn = ArcUi.CreateButton(linkContent, ArcButtonKind.Plain, () => ArcUi.OpenUri(keyUri));
            Grid.SetColumn(getKeyBtn, 1);
            footerGrid.Children.Add(getKeyBtn);
        }

        var stack = new StackPanel { Spacing = 12 };
        stack.Children.Add(intro);
        stack.Children.Add(_fieldBox);
        stack.Children.Add(_feedbackHost);
        stack.Children.Add(footerGrid);

        Content = stack;

        Loaded += (_, _) =>
        {
            ApplyTheme(intro);
            RenderFeedback();
            _passwordBox.Focus(FocusState.Programmatic);
        };
        Unloaded += (_, _) =>
        {
            _testCts?.Cancel();
            _testCts?.Dispose();
            _testCts = null;
        };
        ActualThemeChanged += (_, _) =>
        {
            ApplyTheme(intro);
            RenderFeedback();
        };

        ApplyTheme(intro);
        RenderFeedback();
    }

    private string TrimmedKey => _draft.Trim();
    private bool CanSave => _provider.CanBeKey(TrimmedKey) && !_isTesting;

    private void OnDraftChanged(string value)
    {
        _draft = value;
        _problem = null;
        _fieldBox.IsDanger = false;
        _saveButton.IsEnabled = CanSave;
        RenderFeedback();
    }

    private void ToggleVisibility()
    {
        _isShown = !_isShown;
        if (_isShown)
        {
            _plainBox.Text = _draft;
            _fieldBox.Field = _plainBox;
            _eyeIcon.Symbol = "eye.slash";
            AutomationProperties.SetName(_eyeButton, "Hide the key");
            _plainBox.Focus(FocusState.Programmatic);
            _plainBox.SelectionStart = _plainBox.Text.Length;
        }
        else
        {
            _passwordBox.Password = _draft;
            _fieldBox.Field = _passwordBox;
            _eyeIcon.Symbol = "eye";
            AutomationProperties.SetName(_eyeButton, "Show the key");
            _passwordBox.Focus(FocusState.Programmatic);
        }
    }

    private async Task SaveAsync()
    {
        if (!CanSave) return;

        _testCts?.Cancel();
        _testCts?.Dispose();
        var cts = new CancellationTokenSource();
        _testCts = cts;

        _isTesting = true;
        _problem = null;
        _fieldBox.IsDanger = false;
        _passwordBox.IsEnabled = false;
        _plainBox.IsEnabled = false;
        _saveButton.IsEnabled = false;
        _saveButton.Content = "Checking the key";
        RenderFeedback();

        try
        {
            string key = TrimmedKey;
            KeyAnswer answer = await KeyAnswer.AskAsync(_app.Engine, key, _provider, isSaved: false, cts.Token);
            if (cts.IsCancellationRequested) return;

            if (!answer.IsGood)
            {
                Fail(answer.RefusedMessage ?? "Could not verify the key.");
                return;
            }

            if (!_app.Keys.WriteKey(key, _provider))
            {
                Fail("Windows did not store the key. Try again.");
                return;
            }

            _draft = string.Empty;
            _passwordBox.Password = string.Empty;
            _plainBox.Text = string.Empty;
            _onSaved(answer.Note);
        }
        catch (OperationCanceledException)
        {
        }
        finally
        {
            _isTesting = false;
            _passwordBox.IsEnabled = true;
            _plainBox.IsEnabled = true;
            _saveButton.Content = "Save the key";
            _saveButton.IsEnabled = CanSave;
            RenderFeedback();
        }
    }

    private void Fail(string message)
    {
        _problem = message;
        _fieldBox.IsDanger = true;
        RenderFeedback();
        ArcMotion.AnimateShake(_fieldBox);
    }

    private void ApplyTheme(TextBlock intro)
    {
        ElementTheme theme = ActualTheme;
        intro.Foreground = ArcTheme.SecondaryBrush(theme);
        _eyeIcon.Foreground = ArcTheme.SecondaryBrush(theme);
    }

    private void RenderFeedback()
    {
        _feedbackHost.Children.Clear();
        string? hint = _provider.KeyHint(TrimmedKey);
        string? wrong = _problem ?? hint;

        if (!string.IsNullOrEmpty(wrong))
        {
            _feedbackHost.Children.Add(new ProblemLine
            {
                Text = wrong,
                Tone = _problem is not null ? ArcTone.Danger : ArcTone.Warning,
            });
        }
        else
        {
            _feedbackHost.Children.Add(new TextBlock
            {
                Text = $"Legato asks {_provider.DisplayName()} if the key works, then keeps it in Windows Credential Manager.",
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
                Foreground = ArcTheme.SecondaryBrush(ActualTheme),
                TextWrapping = TextWrapping.Wrap,
            });
        }
    }
}
