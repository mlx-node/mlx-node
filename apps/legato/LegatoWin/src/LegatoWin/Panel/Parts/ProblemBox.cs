#nullable enable

using System;
using System.Threading;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoDesk;
using LegatoWin.AppState;
using LegatoWin.Design;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Windows.System;
using Windows.UI;

namespace LegatoWin.Panel;

/// <summary>
/// Problem title + advice with leading tone mark icon (or spinning ProgressRing when tone is null).
/// Ported 1:1 from LegatoMac/Panel/Parts/ProblemBox.swift PanelProblem.
/// </summary>
public sealed class PanelProblem : UserControl
{
    private readonly LegatoIcon _icon;
    private readonly ProgressRing _spinner;
    private readonly TextBlock _titleBlock;
    private readonly TextBlock _adviceBlock;
    private Tone? _tone;

    public PanelProblem(string title, string advice, Tone? tone = Tone.Danger)
    {
        _tone = tone;

        _icon = new LegatoIcon((tone ?? Tone.Warning).MarkSymbol(), 17)
        {
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
        };

        _spinner = new ProgressRing
        {
            Width = 15,
            Height = 15,
            IsActive = tone is null,
            Visibility = tone is null ? Visibility.Visible : Visibility.Collapsed,
        };

        var markHost = new Grid
        {
            Width = 17,
            Height = 17,
            VerticalAlignment = VerticalAlignment.Top,
            Margin = new Thickness(0, 2, 0, 0),
        };
        markHost.Children.Add(_icon);
        markHost.Children.Add(_spinner);

        _titleBlock = new TextBlock
        {
            Text = title,
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Body),
            TextWrapping = TextWrapping.Wrap,
        };

        _adviceBlock = new TextBlock
        {
            Text = advice,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            TextWrapping = TextWrapping.Wrap,
        };

        var textStack = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 3,
        };
        textStack.Children.Add(_titleBlock);
        textStack.Children.Add(_adviceBlock);

        var grid = new Grid { ColumnSpacing = 9 };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        Grid.SetColumn(markHost, 0);
        Grid.SetColumn(textStack, 1);
        grid.Children.Add(markHost);
        grid.Children.Add(textStack);

        Content = grid;
        IsTabStop = false;
        AutomationProperties.SetName(this, $"{title}. {advice}");
        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    public void Update(string title, string advice, Tone? tone)
    {
        _tone = tone;
        _icon.Symbol = (tone ?? Tone.Warning).MarkSymbol();
        _spinner.IsActive = tone is null;
        _spinner.Visibility = tone is null ? Visibility.Visible : Visibility.Collapsed;
        _titleBlock.Text = title;
        _adviceBlock.Text = advice;
        AutomationProperties.SetName(this, $"{title}. {advice}");
        ApplyTheme();
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _icon.Foreground = _tone is { } t
            ? t.ToArcTone().ColorBrush(theme)
            : new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
        _titleBlock.Foreground = ArcTheme.ForegroundBrush(theme);
        _adviceBlock.Foreground = ArcTheme.SecondaryBrush(theme);
    }
}

/// <summary>
/// Inline cloud provider consent card shown before sending the first text to a third-party provider.
/// Displays "May &lt;company&gt; get your text?", 5 consent facts, privacy link, Allow, and Decline.
/// Ported 1:1 from LegatoMac/Panel/Parts/ProblemBox.swift ConsentCard &amp; ConsentSheet.swift ConsentFacts.
/// </summary>
public sealed class ConsentCard : UserControl
{
    private readonly DeskModel _app;
    private readonly Provider _provider;
    private readonly TextBlock _heading;
    private readonly TextBlock _subhead;
    private readonly StackPanel _factsStack;
    private readonly TextBlock? _policyText;
    private readonly LegatoIcon? _policyIcon;

    public ConsentCard(
        DeskModel app,
        Provider provider,
        Action onAllowed,
        Action onDecline,
        string declineTitle = "Pick another model")
    {
        _app = app;
        _provider = provider;

        _heading = new TextBlock
        {
            Text = $"May {provider.Company()} get your text?",
            FontFamily = ArcFonts.DisplayMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Title3),
            TextWrapping = TextWrapping.Wrap,
        };
        AutomationProperties.SetHeadingLevel(_heading, Microsoft.UI.Xaml.Automation.Peers.AutomationHeadingLevel.Level2);

        _subhead = new TextBlock
        {
            Text = $"{provider.DisplayName()} needs a text to work on it.",
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            TextWrapping = TextWrapping.Wrap,
        };

        var headerStack = new StackPanel { Orientation = Orientation.Vertical, Spacing = 3 };
        headerStack.Children.Add(_heading);
        headerStack.Children.Add(_subhead);

        _factsStack = new StackPanel { Orientation = Orientation.Vertical, Spacing = 8 };
        string whenText = "When you start or compare an action. While the panel is pinned, also with each new selection." +
                          (provider == Provider.Gemini ? " The natural voice sends the text that it reads." : string.Empty);

        _factsStack.Children.Add(BuildFact("text.alignleft", "What is sent", CompanyFacts.SentWords + " Never a picture.", Tone.Neutral));
        _factsStack.Children.Add(BuildFact("clock", "When", whenText, Tone.Neutral));
        _factsStack.Children.Add(BuildFact("arrow.up.forward", "To whom",
            $"To {provider.Company()}, straight from this PC with your own key. Legato has no server in between.", Tone.Neutral));
        _factsStack.Children.Add(BuildFact("calendar", "How long", provider.KeptWords(), Tone.Neutral));

        if (provider.FreeKeyWords() is { } freeWords)
        {
            _factsStack.Children.Add(BuildFact("exclamationmark.triangle", "With a free key", freeWords, Tone.Warning));
        }

        var root = new StackPanel { Orientation = Orientation.Vertical, Spacing = 14 };
        root.Children.Add(headerStack);
        root.Children.Add(_factsStack);

        if (provider.PolicyPage() is { } policyUri)
        {
            _policyText = new TextBlock
            {
                Text = $"What {provider.Company()} does with your data",
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
                TextDecorations = global::Windows.UI.Text.TextDecorations.Underline,
                VerticalAlignment = VerticalAlignment.Center,
            };
            _policyIcon = new LegatoIcon("arrow.up.right", 13)
            {
                VerticalAlignment = VerticalAlignment.Center,
            };

            var linkRow = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Spacing = 6,
                VerticalAlignment = VerticalAlignment.Center,
            };
            linkRow.Children.Add(_policyText);
            linkRow.Children.Add(_policyIcon);

            var linkBtn = new Button
            {
                Content = linkRow,
                MinHeight = 22,
                Padding = new Thickness(2, 2, 4, 2),
                HorizontalAlignment = HorizontalAlignment.Left,
                UseSystemFocusVisuals = false,
            };
            PanelUi.ApplyStyle(linkBtn, "ArcQuietButtonStyle");
            linkBtn.MinHeight = 22;
            linkBtn.Padding = new Thickness(2, 2, 4, 2);
            ArcFocusRing.SetRadius(linkBtn, 6);
            linkBtn.Click += (_, _) => _ = Launcher.LaunchUriAsync(policyUri);
            root.Children.Add(linkBtn);
        }

        var buttons = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
        buttons.Children.Add(PanelUi.CreatePrimaryButton("Allow", () =>
        {
            _app.Allow(_provider, true);
            onAllowed();
        }));
        buttons.Children.Add(PanelUi.CreateSecondaryButton(declineTitle, onDecline));
        root.Children.Add(buttons);

        Content = root;
        IsTabStop = false;
        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    private UIElement BuildFact(string symbol, string title, string text, Tone tone)
    {
        var icon = new LegatoIcon(symbol, 15)
        {
            VerticalAlignment = VerticalAlignment.Top,
            Margin = new Thickness(0, 2, 0, 0),
            Tag = tone,
        };

        var titleBlock = new TextBlock
        {
            Text = title,
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Tag = "FactTitle",
        };

        var bodyBlock = new TextBlock
        {
            Text = text,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            TextWrapping = TextWrapping.Wrap,
            Tag = "FactBody",
        };

        var stack = new StackPanel { Orientation = Orientation.Vertical, Spacing = 1 };
        stack.Children.Add(titleBlock);
        stack.Children.Add(bodyBlock);

        var grid = new Grid { ColumnSpacing = 10 };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        Grid.SetColumn(icon, 0);
        Grid.SetColumn(stack, 1);
        grid.Children.Add(icon);
        grid.Children.Add(stack);

        AutomationProperties.SetName(grid, $"{title}: {text}");
        return grid;
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _heading.Foreground = ArcTheme.ForegroundBrush(theme);
        _subhead.Foreground = ArcTheme.SecondaryBrush(theme);
        if (_policyText is not null) _policyText.Foreground = ArcTheme.ForegroundBrush(theme);
        if (_policyIcon is not null) _policyIcon.Foreground = ArcTheme.SecondaryBrush(theme);

        foreach (UIElement child in _factsStack.Children)
        {
            if (child is Grid g)
            {
                foreach (UIElement el in g.Children)
                {
                    if (el is LegatoIcon icon && icon.Tag is Tone t)
                    {
                        icon.Foreground = t.ToArcTone().ColorBrush(theme);
                    }
                    else if (el is StackPanel sp)
                    {
                        foreach (UIElement tb in sp.Children)
                        {
                            if (tb is TextBlock block)
                            {
                                block.Foreground = block.Tag is "FactTitle"
                                    ? ArcTheme.ForegroundBrush(theme)
                                    : ArcTheme.SecondaryBrush(theme);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// <summary>
/// Live Portato recovery card backed by <see cref="PortatoWatch"/>: offers "Get Portato", "Open Portato",
/// and automatically retries once Portato becomes Ready.
/// Ported 1:1 from LegatoMac/Panel/Parts/ProblemBox.swift PortatoHelp.
/// </summary>
public sealed class PortatoHelp : UserControl
{
    private readonly DeskModel _app;
    private readonly WritingProblem _problem;
    private readonly Func<PanelChangeKind?> _change;
    private readonly PortatoWatch _watch;
    private readonly Action? _onReady;
    private readonly Action _onAgain;

    private readonly PanelProblem _problemView;
    private readonly StackPanel _buttonRow;

    private CancellationTokenSource? _followCts;
    private bool _wasReady;

    public PortatoHelp(
        DeskModel app,
        WritingProblem problem,
        PortatoWatch watch,
        Action onAgain,
        Func<PanelChangeKind?>? change = null,
        Action? onReady = null)
    {
        _app = app;
        _problem = problem;
        _watch = watch;
        _onAgain = onAgain;
        _change = change ?? (() => null);
        _onReady = onReady;
        _wasReady = watch.IsReady;

        _problemView = new PanelProblem(problem.Title(), problem.Advice(), Tone.Warning);
        _buttonRow = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };

        var stack = new StackPanel { Orientation = Orientation.Vertical, Spacing = 10 };
        stack.Children.Add(_problemView);
        stack.Children.Add(_buttonRow);

        Content = stack;
        IsTabStop = false;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        Refresh();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _watch.Changed += OnWatchChanged;
        _followCts = new CancellationTokenSource();
        _ = _watch.FollowAsync(_followCts.Token);
        Refresh();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _watch.Changed -= OnWatchChanged;
        _followCts?.Cancel();
        _followCts?.Dispose();
        _followCts = null;
    }

    private void OnWatchChanged()
    {
        void Update()
        {
            Refresh();
            bool nowReady = _watch.IsReady;
            if (nowReady && !_wasReady && _change() is null)
            {
                (_onReady ?? _onAgain)();
            }
            _wasReady = nowReady;
        }

        if (DispatcherQueue is { } dq && !dq.HasThreadAccess)
            dq.TryEnqueue(Update);
        else
            Update();
    }

    private void Refresh()
    {
        string promise = _onReady is null && _change() is null ? " The answer comes by itself." : string.Empty;

        if (_watch.IsOpening)
        {
            _problemView.Update("Portato is starting", $"This can take a minute.{promise}", null);
        }
        else
        {
            switch (_watch.Status.State)
            {
                case PortatoState.Missing:
                    _problemView.Update("Portato is not on this PC", "Install it, or pick another model in the settings.", Tone.Warning);
                    break;
                case PortatoState.Ready:
                    switch (_change())
                    {
                        case null:
                            _problemView.Update(_problem.Title(), _problem.Advice(), Tone.Danger);
                            break;
                        case PanelChangeKind.Text:
                            _problemView.Update("Portato is ready", "Start again with the text that you changed.", Tone.Success);
                            break;
                        case PanelChangeKind.Stopped:
                            _problemView.Update("Portato is ready", "You stopped it. Try again when you want the answer.", Tone.Success);
                            break;
                        case PanelChangeKind.Model:
                            _problemView.Update("Portato is ready", "Your text would go to another model now, so nothing was sent.", Tone.Success);
                            break;
                    }
                    break;
                case PortatoState.Closed:
                    _problemView.Update("Portato is not open", "Your model runs in it. Legato opens it behind your windows.", Tone.Warning);
                    break;
                case PortatoState.EngineOff:
                    _problemView.Update("The engine on this PC is off", $"Start the engine in Portato.{promise}", Tone.Warning);
                    break;
            }
        }

        _buttonRow.Children.Clear();
        switch (_watch.Status.State)
        {
            case PortatoState.Missing:
                _buttonRow.Children.Add(PanelUi.CreateSecondaryButton("Get Portato", () => _ = Launcher.LaunchUriAsync(PortatoWatch.Website)));
                break;
            case PortatoState.Closed:
            case PortatoState.EngineOff:
                Button openBtn = PanelUi.CreateSecondaryButton("Open Portato", _watch.Open);
                openBtn.IsEnabled = !_watch.IsOpening;
                _buttonRow.Children.Add(openBtn);
                break;
            case PortatoState.Ready:
                _buttonRow.Children.Add(PanelUi.CreateSecondaryButton("Try again", _onAgain));
                break;
        }
        _buttonRow.Children.Add(PanelUi.CreateSecondaryButton("Pick another model", () => _app.ShowSettings(SettingsPage.Model)));
    }
}

/// <summary>
/// Renders a <see cref="WritingProblem"/> with appropriate recovery actions:
/// inline <see cref="ConsentCard"/>, live <see cref="PortatoHelp"/>, or generic problem + Retry/Settings links.
/// Ported 1:1 from LegatoMac/Panel/Parts/ProblemBox.swift.
/// </summary>
public sealed class ProblemBox : UserControl
{
    private readonly DeskModel _app;
    private readonly WritingProblem _problem;
    private readonly bool _isMain;
    private readonly Func<PanelChangeKind?> _change;
    private readonly Action? _onReady;
    private readonly Action _onAgain;
    private readonly ContentPresenter _host;

    private bool _isAskingConsent;

    public ProblemBox(
        DeskModel app,
        WritingProblem problem,
        bool isMain,
        Action onAgain,
        Func<PanelChangeKind?>? change = null,
        Action? onReady = null)
    {
        _app = app;
        _problem = problem;
        _isMain = isMain;
        _onAgain = onAgain;
        _change = change ?? (() => null);
        _onReady = onReady;

        _host = new ContentPresenter { HorizontalAlignment = HorizontalAlignment.Stretch };
        Content = _host;
        IsTabStop = false;
        Rebuild();
    }

    private bool IsLocalPortato =>
        _problem.IsOnThisDevice &&
        _problem.Kind is WritingProblemKind.HostAway or WritingProblemKind.EngineOff;

    private Tone ProblemTone => _problem.Kind switch
    {
        WritingProblemKind.NotSetUp or
        WritingProblemKind.NeedsConsent or
        WritingProblemKind.EngineOff or
        WritingProblemKind.EngineStarting or
        WritingProblemKind.NoModel or
        WritingProblemKind.TextTooLong or
        WritingProblemKind.Declined => Tone.Warning,
        _ => Tone.Danger,
    };

    private void Rebuild()
    {
        if (_problem.Kind == WritingProblemKind.NeedsConsent &&
            _problem.Provider is { } provider &&
            (_isMain || _isAskingConsent))
        {
            _host.Content = new ConsentCard(
                _app,
                provider,
                onAllowed: _onAgain,
                onDecline: () =>
                {
                    if (_isMain)
                    {
                        _app.ShowSettings(SettingsPage.Model);
                    }
                    else
                    {
                        _isAskingConsent = false;
                        Rebuild();
                    }
                });
            return;
        }

        if (IsLocalPortato)
        {
            _host.Content = new PortatoHelp(
                _app,
                _problem,
                _app.CreatePortatoWatch(),
                _onAgain,
                _change,
                _onReady);
            return;
        }

        string advice = _problem.Kind == WritingProblemKind.NeedsConsent
            ? "Nothing went there yet. Read first what is sent, and when."
            : _problem.Advice();

        var stack = new StackPanel { Orientation = Orientation.Vertical, Spacing = 10 };
        stack.Children.Add(new PanelProblem(_problem.Title(), advice, ProblemTone));

        var buttons = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
        if (_problem.Kind == WritingProblemKind.NeedsConsent)
        {
            buttons.Children.Add(PanelUi.CreateSecondaryButton("Read and allow", () =>
            {
                _isAskingConsent = true;
                Rebuild();
            }));
        }
        else
        {
            if (_problem.Kind is not (WritingProblemKind.TextTooLong or WritingProblemKind.NotSetUp))
            {
                buttons.Children.Add(PanelUi.CreateSecondaryButton("Try again", _onAgain));
            }
            if (_problem.IsFixedInApp())
            {
                string label = _isMain
                    ? (_problem.Kind == WritingProblemKind.NotSetUp ? "Pick a model" : "Open settings")
                    : "Pick another model";
                SettingsPage page = _isMain ? SettingsPage.Model : SettingsPage.Compare;
                buttons.Children.Add(PanelUi.CreateSecondaryButton(label, () => _app.ShowSettings(page)));
            }
        }

        if (buttons.Children.Count > 0)
        {
            stack.Children.Add(buttons);
        }

        _host.Content = stack;
    }
}
