#nullable enable

using System;
using System.Collections.Generic;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.AppState;
using LegatoWin.Design;
using LegatoWin.Pill;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Shapes;
using Windows.ApplicationModel.DataTransfer;
using Windows.Foundation;
using Windows.UI;

namespace LegatoWin.Panel;

/// <summary>
/// Root UI of the floating Legato panel:
/// - Fixed 440px width, 20px corner radius
/// - PanelHeader + sliding Work / Recent pages + scrollable middle + PanelFooter
/// - Drag-and-drop overlay (DropMark with dashed border) for files, images, and text
/// - PillRest fade-out overlay during Pill -> Panel morph
/// - Pointer-hover anti-jitter height hold.
/// Ported 1:1 from LegatoMac/Panel/PanelView.swift.
/// </summary>
public sealed class PanelView : UserControl
{
    public const double Radius = ArcTheme.CardRadius; // 20
    public const double PanelWidth = 440.0;

    private readonly DeskModel _app;
    private readonly PanelModel _model;
    private readonly PanelBounds _bounds;
    private readonly PanelEntrance _entrance;

    private readonly Grid _root;
    private readonly PanelHeader _header;
    private readonly Grid _pageHost;

    // Work page
    private readonly Grid _workPage;
    private readonly StackPanel _workTopStack;
    private readonly SourceBox _sourceBox;
    private readonly LanguageBar _languageBar;
    private readonly Grid _workMiddleHost;
    private readonly ScrollViewer _workScroll;
    private readonly StackPanel _workMiddleStack;
    private readonly Hairline _workMiddleHairline;
    private readonly Border _workFooterHost;
    private readonly PanelFooter _footer;

    // Work middle dynamic parts
    private readonly PanelPart _readingPictureView;
    private readonly TextBlock _readingPictureLabel;
    private readonly PanelPart _sourceVoiceHintPart;
    private readonly VoiceHint _sourceVoiceHint;
    private readonly Hairline _sourceVoiceHairline;
    private readonly PanelPart _nothingSelectedPart;
    private readonly ContentPresenter _noticeHost;
    private readonly ContentPresenter _mainAnswerHost;
    private readonly ComparedAnswers _comparedAnswers;
    private readonly ContentPresenter _firstProblemHost;

    // Recent page
    private readonly Grid _recentPage;
    private readonly ScrollViewer _recentScroll;
    private readonly RecentList _recentList;
    private readonly Hairline _recentHairline;
    private readonly RecentFoot _recentFoot;

    // Overlays
    private readonly Grid _pillRestHost;
    private PillView? _pillRestView;
    private readonly Grid _dropMarkOverlay;
    private readonly Border _dropMarkFill;
    private readonly Rectangle _dropMarkDashed;
    private readonly LegatoIcon _dropMarkIcon;
    private readonly TextBlock _dropMarkText;

    // Tracking for minimal rebuilds
    private PanelNotice? _renderedNotice;
    private PanelAnswer? _renderedMainAnswer;
    private CheckRun? _renderedCheckRun;
    private AnswerBox? _activeMainAnswerBox;
    private CheckBox? _activeCheckBox;
    private WritingProblem? _renderedFirstProblem;
    private PanelPageKind _lastPage = PanelPageKind.Work;

    // Height tracking + anti-jitter hold
    private bool _isOverHead;
    private bool _isOverFoot;
    private double _headHeight;
    private double _workTopHeight;
    private double _workMiddleHeight;
    private double _workFootHeight;
    private double _recentMiddleHeight;
    private double _recentFootHeight;
    private double _lastReportedHeight;

    public SourceBox SourceBox => _sourceBox;

    /// <summary>Raised when the desired panel DIP height changes (and is not held by pointer hover).</summary>
    public event Action<double>? WantedHeightChanged;

    public PanelView(
        DeskModel app,
        PanelModel model,
        PanelBounds bounds,
        PanelEntrance entrance,
        Action close)
    {
        _app = app;
        _model = model;
        _bounds = bounds;
        _entrance = entrance;

        HorizontalAlignment = HorizontalAlignment.Stretch;
        AllowDrop = true;
        IsTabStop = false;

        // ---------------------------------------------------------------------
        // Header
        // ---------------------------------------------------------------------
        _header = new PanelHeader(_app, _model, _bounds, _entrance, close);
        _header.PointerEntered += (_, _) => SetOverHead(true);
        _header.PointerExited += (_, _) => SetOverHead(false);
        _header.SizeChanged += (_, e) =>
        {
            _headHeight = e.NewSize.Height;
            ReportHeightIfReady();
        };

        // ---------------------------------------------------------------------
        // Work Page
        // ---------------------------------------------------------------------
        _sourceBox = new SourceBox(_model);
        _languageBar = new LanguageBar(_model);

        _workTopStack = new StackPanel { Orientation = Orientation.Vertical, Spacing = 0 };
        _workTopStack.Children.Add(_sourceBox);
        _workTopStack.Children.Add(_languageBar);
        _workTopStack.SizeChanged += (_, e) =>
        {
            _workTopHeight = e.NewSize.Height;
            ReportHeightIfReady();
        };

        // Middle dynamic parts
        _readingPictureLabel = new TextBlock
        {
            Text = "Reading the text on this PC",
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
        };
        var readingStack = new StackPanel { Orientation = Orientation.Vertical, Spacing = 8 };
        readingStack.Children.Add(_readingPictureLabel);
        readingStack.Children.Add(new WaitLines { LineHeight = 23 });
        _readingPictureView = new PanelPart(readingStack) { Visibility = Visibility.Collapsed };
        AutomationProperties.SetName(_readingPictureView, "Reading the text");

        _sourceVoiceHint = new VoiceHint(_app, _model, PanelModel.SourceId);
        _sourceVoiceHintPart = new PanelPart(_sourceVoiceHint) { Visibility = Visibility.Collapsed };
        _sourceVoiceHairline = new Hairline { Visibility = Visibility.Collapsed };

        _nothingSelectedPart = new PanelPart(
            new HintLine("No text is selected. You can type or paste one here.", Tone.Warning))
        {
            Visibility = Visibility.Collapsed,
        };

        _noticeHost = new ContentPresenter
        {
            HorizontalAlignment = HorizontalAlignment.Stretch,
            Visibility = Visibility.Collapsed,
        };

        _mainAnswerHost = new ContentPresenter
        {
            HorizontalAlignment = HorizontalAlignment.Stretch,
            Visibility = Visibility.Collapsed,
        };

        _comparedAnswers = new ComparedAnswers(_app, _model, _bounds);

        _firstProblemHost = new ContentPresenter
        {
            HorizontalAlignment = HorizontalAlignment.Stretch,
            Visibility = Visibility.Collapsed,
        };

        _workMiddleStack = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 0,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Top,
        };
        _workMiddleStack.Children.Add(_readingPictureView);
        _workMiddleStack.Children.Add(_sourceVoiceHintPart);
        _workMiddleStack.Children.Add(_sourceVoiceHairline);
        _workMiddleStack.Children.Add(_nothingSelectedPart);
        _workMiddleStack.Children.Add(_noticeHost);
        _workMiddleStack.Children.Add(_mainAnswerHost);
        _workMiddleStack.Children.Add(_comparedAnswers);
        _workMiddleStack.Children.Add(_firstProblemHost);
        _workMiddleStack.SizeChanged += (_, e) =>
        {
            _workMiddleHeight = e.NewSize.Height;
            if (_workMiddleHairline is not null)
                _workMiddleHairline.Visibility = _workMiddleHeight > 0.5 ? Visibility.Visible : Visibility.Collapsed;
            ReportHeightIfReady();
        };

        _workScroll = new ScrollViewer
        {
            Content = _workMiddleStack,
            HorizontalScrollMode = ScrollMode.Disabled,
            HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled,
            VerticalScrollMode = ScrollMode.Auto,
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            ZoomMode = ZoomMode.Disabled,
        };

        _workMiddleHairline = new Hairline
        {
            VerticalAlignment = VerticalAlignment.Top,
            Visibility = Visibility.Collapsed,
        };

        _workMiddleHost = new Grid();
        _workMiddleHost.Children.Add(_workScroll);
        _workMiddleHost.Children.Add(_workMiddleHairline);

        _footer = new PanelFooter(_app, _model, _bounds);
        _footer.PointerOverActionsChanged += SetOverFoot;

        _workFooterHost = new Border
        {
            Child = _footer,
            HorizontalAlignment = HorizontalAlignment.Stretch,
        };
        _workFooterHost.SizeChanged += (_, e) =>
        {
            _workFootHeight = e.NewSize.Height;
            ReportHeightIfReady();
        };

        _workPage = new Grid();
        _workPage.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        _workPage.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        _workPage.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        Grid.SetRow(_workTopStack, 0);
        Grid.SetRow(_workMiddleHost, 1);
        Grid.SetRow(_workFooterHost, 2);
        _workPage.Children.Add(_workTopStack);
        _workPage.Children.Add(_workMiddleHost);
        _workPage.Children.Add(_workFooterHost);

        // ---------------------------------------------------------------------
        // Recent Page
        // ---------------------------------------------------------------------
        var recentTopSpacer = new Border { Height = 6, IsHitTestVisible = false };

        _recentList = new RecentList(_model)
        {
            VerticalAlignment = VerticalAlignment.Top,
        };
        _recentList.SizeChanged += (_, e) =>
        {
            _recentMiddleHeight = e.NewSize.Height;
            if (_recentHairline is not null)
                _recentHairline.Visibility = _recentMiddleHeight > 0.5 ? Visibility.Visible : Visibility.Collapsed;
            ReportHeightIfReady();
        };

        _recentScroll = new ScrollViewer
        {
            Content = _recentList,
            HorizontalScrollMode = ScrollMode.Disabled,
            HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled,
            VerticalScrollMode = ScrollMode.Auto,
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            ZoomMode = ZoomMode.Disabled,
        };
        _recentHairline = new Hairline
        {
            VerticalAlignment = VerticalAlignment.Top,
            Visibility = Visibility.Collapsed,
        };

        var recentMiddleHost = new Grid();
        recentMiddleHost.Children.Add(_recentScroll);
        recentMiddleHost.Children.Add(_recentHairline);

        _recentFoot = new RecentFoot(_model);
        _recentFoot.SizeChanged += (_, e) =>
        {
            _recentFootHeight = e.NewSize.Height;
            ReportHeightIfReady();
        };

        _recentPage = new Grid { Visibility = Visibility.Collapsed };
        _recentPage.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        _recentPage.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        _recentPage.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        Grid.SetRow(recentTopSpacer, 0);
        Grid.SetRow(recentMiddleHost, 1);
        Grid.SetRow(_recentFoot, 2);
        _recentPage.Children.Add(recentTopSpacer);
        _recentPage.Children.Add(recentMiddleHost);
        _recentPage.Children.Add(_recentFoot);

        _pageHost = new Grid();
        _pageHost.Children.Add(_workPage);
        _pageHost.Children.Add(_recentPage);

        // Main vertical layout
        var mainGrid = new Grid();
        mainGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        mainGrid.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        Grid.SetRow(_header, 0);
        Grid.SetRow(_pageHost, 1);
        mainGrid.Children.Add(_header);
        mainGrid.Children.Add(_pageHost);

        // ---------------------------------------------------------------------
        // PillRest overlay (during initial 25% of pill -> panel morph)
        // ---------------------------------------------------------------------
        _pillRestHost = new Grid
        {
            HorizontalAlignment = HorizontalAlignment.Left,
            VerticalAlignment = VerticalAlignment.Top,
            FlowDirection = FlowDirection.LeftToRight,
            IsHitTestVisible = false,
            Visibility = Visibility.Collapsed,
        };
        AutomationProperties.SetAccessibilityView(_pillRestHost, Microsoft.UI.Xaml.Automation.Peers.AccessibilityView.Raw);

        // ---------------------------------------------------------------------
        // DropMark drag-and-drop overlay
        // ---------------------------------------------------------------------
        _dropMarkFill = new Border
        {
            CornerRadius = new CornerRadius(Radius),
            IsHitTestVisible = false,
        };

        _dropMarkDashed = new Rectangle
        {
            RadiusX = Radius - 6,
            RadiusY = Radius - 6,
            StrokeThickness = 1,
            StrokeDashArray = new DoubleCollection { 5, 4 },
            Margin = new Thickness(6),
            IsHitTestVisible = false,
        };

        _dropMarkIcon = new LegatoIcon("text.viewfinder", 16) { VerticalAlignment = VerticalAlignment.Center };
        _dropMarkText = new TextBlock
        {
            Text = "Drop it to read its text",
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            VerticalAlignment = VerticalAlignment.Center,
        };
        var dropLabelRow = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
            IsHitTestVisible = false,
        };
        dropLabelRow.Children.Add(_dropMarkIcon);
        dropLabelRow.Children.Add(_dropMarkText);

        _dropMarkOverlay = new Grid
        {
            IsHitTestVisible = false,
            Visibility = Visibility.Collapsed,
        };
        _dropMarkOverlay.Children.Add(_dropMarkFill);
        _dropMarkOverlay.Children.Add(_dropMarkDashed);
        _dropMarkOverlay.Children.Add(dropLabelRow);

        _root = new Grid();
        _root.Children.Add(mainGrid);
        _root.Children.Add(_pillRestHost);
        _root.Children.Add(_dropMarkOverlay);

        Content = _root;

        DragOver += OnDragOver;
        DragLeave += OnDragLeave;
        Drop += OnDrop;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) => ApplyTheme();

        ApplyTheme();
        Refresh();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _model.StateChanged += OnModelStateChanged;
        _bounds.Changed += OnBoundsChanged;
        _entrance.Changed += OnEntranceChanged;
        Refresh();
        ApplyEntrance();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _model.StateChanged -= OnModelStateChanged;
        _bounds.Changed -= OnBoundsChanged;
        _entrance.Changed -= OnEntranceChanged;
    }

    private void OnModelStateChanged()
    {
        if (DispatcherQueue is { } dq && !dq.HasThreadAccess)
            dq.TryEnqueue(Refresh);
        else
            Refresh();
    }

    private void OnBoundsChanged()
    {
        if (DispatcherQueue is { } dq && !dq.HasThreadAccess)
            dq.TryEnqueue(ApplyBounds);
        else
            ApplyBounds();
    }

    private void OnEntranceChanged()
    {
        if (DispatcherQueue is { } dq && !dq.HasThreadAccess)
            dq.TryEnqueue(ApplyEntrance);
        else
            ApplyEntrance();
    }

    /// <summary>Measures the ideal full panel height at 440px width (clamped to <see cref="PanelBounds.Most"/>).</summary>
    public double MeasureDesiredHeight()
    {
        _header.Measure(new Size(PanelWidth, double.PositiveInfinity));
        double headH = Math.Ceiling(_header.DesiredSize.Height);

        double pageH;
        if (_model.Page == PanelPageKind.Work)
        {
            _workTopStack.Measure(new Size(PanelWidth, double.PositiveInfinity));
            _workMiddleStack.Measure(new Size(PanelWidth, double.PositiveInfinity));
            _workFooterHost.Measure(new Size(PanelWidth, double.PositiveInfinity));
            pageH = Math.Ceiling(_workTopStack.DesiredSize.Height) +
                    Math.Ceiling(_workMiddleStack.DesiredSize.Height) +
                    Math.Ceiling(_workFooterHost.DesiredSize.Height);
        }
        else
        {
            _recentList.Measure(new Size(PanelWidth, double.PositiveInfinity));
            _recentFoot.Measure(new Size(PanelWidth, double.PositiveInfinity));
            pageH = 6.0 +
                    Math.Ceiling(_recentList.DesiredSize.Height) +
                    Math.Ceiling(_recentFoot.DesiredSize.Height);
        }

        // +2px for DeskPanelWindow border
        return Math.Min(Math.Max(60.0, headH + pageH + 2.0), _bounds.Most);
    }

    /// <summary>
    /// If any visible <see cref="StreamingTextBlock"/> currently has selected text, copies its clean text
    /// (stripping removed diff words and thin spaces) to the clipboard and returns true.
    /// </summary>
    public bool TryCopyActiveTextSelection()
    {
        if (_activeCheckBox?.TextView.HasSelection == true)
        {
            return _activeCheckBox.TextView.CopySelectionToClipboard();
        }
        if (_activeMainAnswerBox?.TextView.HasSelection == true)
        {
            return _activeMainAnswerBox.TextView.CopySelectionToClipboard();
        }
        foreach (AnswerBox box in _comparedAnswers.ActiveBoxes)
        {
            if (box.TextView.HasSelection)
            {
                return box.TextView.CopySelectionToClipboard();
            }
        }
        return false;
    }

    public void Refresh()
    {
        _header.Refresh();

        bool isRecent = _model.Page == PanelPageKind.Recent;
        bool pageChanged = _lastPage != _model.Page;
        _lastPage = _model.Page;

        _workPage.Visibility = isRecent ? Visibility.Collapsed : Visibility.Visible;
        _recentPage.Visibility = isRecent ? Visibility.Visible : Visibility.Collapsed;

        if (pageChanged && IsLoaded)
        {
            UIElement incoming = isRecent ? _recentPage : _workPage;
            ArcMotion.AnimateEntrance(incoming, offsetY: 0, offsetX: isRecent ? 24 : -24, duration: ArcMotion.Standard);
        }

        if (isRecent)
        {
            _recentList.Refresh();
        }
        else
        {
            RefreshWorkPage();
        }

        ApplyBounds();
        ReportHeightIfReady();
    }

    private void RefreshWorkPage()
    {
        bool isReading = _model.IsReading;
        bool isAboutAnotherApp = _model.Notice is not null && !_model.Notice.IsNothingSelected;
        bool hasText = (_model.IsTextOpen && !isReading && !isAboutAnotherApp) || !_model.IsBlank;
        bool hasLanguages = _model.Choice?.TakesLanguage == true && !isReading && !isAboutAnotherApp;

        _sourceBox.Visibility = hasText ? Visibility.Visible : Visibility.Collapsed;
        if (hasText) _sourceBox.Refresh();

        _languageBar.Visibility = hasLanguages ? Visibility.Visible : Visibility.Collapsed;
        if (hasLanguages) _languageBar.Refresh();

        // Middle content
        _readingPictureView.Visibility = isReading ? Visibility.Visible : Visibility.Collapsed;

        if (isReading)
        {
            _sourceVoiceHintPart.Visibility = Visibility.Collapsed;
            _sourceVoiceHairline.Visibility = Visibility.Collapsed;
            _nothingSelectedPart.Visibility = Visibility.Collapsed;
            _noticeHost.Visibility = Visibility.Collapsed;
            _mainAnswerHost.Visibility = Visibility.Collapsed;
            _comparedAnswers.Visibility = Visibility.Collapsed;
            _firstProblemHost.Visibility = Visibility.Collapsed;
        }
        else
        {
            bool hasSourceVoiceProblem = _model.ProblemOfVoice(PanelModel.SourceId) is not null;
            _sourceVoiceHintPart.Visibility = hasSourceVoiceProblem ? Visibility.Visible : Visibility.Collapsed;
            if (hasSourceVoiceProblem) _sourceVoiceHint.Refresh();
            _sourceVoiceHairline.Visibility = hasSourceVoiceProblem &&
                                              (_model.Work?.CurrentAnswers is not null || _model.Notice is not null)
                ? Visibility.Visible
                : Visibility.Collapsed;

            bool isNothingSelected = _model.Notice?.IsNothingSelected == true;
            _nothingSelectedPart.Visibility = isNothingSelected ? Visibility.Visible : Visibility.Collapsed;

            bool hasOtherNotice = _model.Notice is not null && !isNothingSelected;
            _noticeHost.Visibility = hasOtherNotice ? Visibility.Visible : Visibility.Collapsed;
            if (hasOtherNotice && _model.Notice is { } notice)
            {
                if (!Equals(_renderedNotice, notice))
                {
                    _renderedNotice = notice;
                    _noticeHost.Content = new NoticePart(_app, _model, notice);
                }
            }
            else
            {
                _renderedNotice = null;
                _noticeHost.Content = null;
            }

            if (_model.Work is { CurrentAnswers: { } answers })
            {
                _firstProblemHost.Visibility = Visibility.Collapsed;
                _renderedFirstProblem = null;
                _firstProblemHost.Content = null;

                _mainAnswerHost.Visibility = Visibility.Visible;
                if (answers.Check is { } check)
                {
                    if (!ReferenceEquals(_renderedCheckRun, check))
                    {
                        _renderedCheckRun = check;
                        _renderedMainAnswer = null;
                        _activeMainAnswerBox = null;
                        _activeCheckBox = new CheckBox(_app, _model, _bounds, check, answers.Main);
                        _mainAnswerHost.Content = _activeCheckBox;
                    }
                    _activeCheckBox?.Refresh();
                }
                else
                {
                    if (!ReferenceEquals(_renderedMainAnswer, answers.Main))
                    {
                        _renderedMainAnswer = answers.Main;
                        _renderedCheckRun = null;
                        _activeCheckBox = null;
                        _activeMainAnswerBox = new AnswerBox(_app, _model, _bounds, answers.Main);
                        _mainAnswerHost.Content = _activeMainAnswerBox;
                    }
                    _activeMainAnswerBox?.Refresh();
                }

                _comparedAnswers.Refresh();
            }
            else
            {
                _mainAnswerHost.Visibility = Visibility.Collapsed;
                _renderedMainAnswer = null;
                _renderedCheckRun = null;
                _activeMainAnswerBox = null;
                _activeCheckBox = null;
                _mainAnswerHost.Content = null;
                _comparedAnswers.Refresh();

                WritingProblem? firstProblem = _model.Notice is null ? _model.Engine.Problem : null;
                _firstProblemHost.Visibility = firstProblem is not null ? Visibility.Visible : Visibility.Collapsed;
                if (firstProblem is not null)
                {
                    if (!Equals(_renderedFirstProblem, firstProblem))
                    {
                        _renderedFirstProblem = firstProblem;
                        _firstProblemHost.Content = new PanelPart(new ProblemBox(
                            _app,
                            firstProblem,
                            isMain: true,
                            onAgain: () =>
                            {
                                _renderedFirstProblem = null;
                                _model.Start();
                            },
                            onReady: () =>
                            {
                                _renderedFirstProblem = null;
                                Refresh();
                            }));
                    }
                }
                else
                {
                    _renderedFirstProblem = null;
                    _firstProblemHost.Content = null;
                }
            }
        }

        // Footer
        bool showFooter = _model.Work is not null && !isReading;
        _workFooterHost.Visibility = showFooter ? Visibility.Visible : Visibility.Collapsed;
        if (showFooter) _footer.Refresh();
    }

    private void ApplyBounds()
    {
        _dropMarkOverlay.Visibility = _bounds.IsTarget ? Visibility.Visible : Visibility.Collapsed;
        ReportHeightIfReady();
    }

    private void ApplyEntrance()
    {
        _pageHost.Opacity = _entrance.Shown;

        if (_entrance.Pill is { } pill && _entrance.Moved < 0.25)
        {
            if (_pillRestView is null)
            {
                _pillRestView = new PillView(
                    app: _app,
                    choices: pill.Choices,
                    source: null,
                    pick: _ => { },
                    goneId: pill.Choice.Id);
                _pillRestHost.Children.Clear();
                _pillRestHost.Children.Add(_pillRestView);
            }
            _pillRestHost.Opacity = Math.Clamp(1.0 - _entrance.Moved / 0.25, 0.0, 1.0);
            _pillRestHost.Visibility = Visibility.Visible;
        }
        else if (_pillRestHost.Visibility == Visibility.Visible)
        {
            _pillRestHost.Visibility = Visibility.Collapsed;
            _pillRestHost.Children.Clear();
            _pillRestView = null;
        }
    }

    private void SetOverHead(bool over)
    {
        if (_isOverHead == over) return;
        _isOverHead = over;
        if (!IsHeld) ReportHeightIfReady();
    }

    private void SetOverFoot(bool over)
    {
        if (_isOverFoot == over) return;
        _isOverFoot = over;
        if (!IsHeld) ReportHeightIfReady();
    }

    /// <summary>True while pointer hovers controls that would shift away if panel height changed.</summary>
    private bool IsHeld => _bounds.Edge == VerticalEdge.Top ? _isOverFoot : _isOverHead;

    private void ReportHeightIfReady()
    {
        if (!IsLoaded) return;
        if (IsHeld && _lastReportedHeight > 0) return;

        double head = _headHeight > 0 ? _headHeight : 42.0;
        double page = _model.Page == PanelPageKind.Work
            ? _workTopHeight + _workMiddleHeight + (_workFooterHost.Visibility == Visibility.Visible ? _workFootHeight : 0.0)
            : 6.0 + _recentMiddleHeight + _recentFootHeight;

        double wanted = Math.Min(Math.Max(60.0, Math.Ceiling(head + page + 2.0)), _bounds.Most);
        if (Math.Abs(wanted - _lastReportedHeight) >= 0.5)
        {
            _lastReportedHeight = wanted;
            WantedHeightChanged?.Invoke(wanted);
        }
    }

    // -------------------------------------------------------------------------
    // Drag & Drop
    // -------------------------------------------------------------------------

    private void OnDragOver(object sender, DragEventArgs e)
    {
        if (GivenText.CanAcceptDrag(e.DataView))
        {
            e.AcceptedOperation = DataPackageOperation.Copy;
            e.DragUIOverride.IsCaptionVisible = false;
            e.DragUIOverride.IsGlyphVisible = false;
            _bounds.IsTarget = true;
        }
        else
        {
            e.AcceptedOperation = DataPackageOperation.None;
            _bounds.IsTarget = false;
        }
    }

    private void OnDragLeave(object sender, DragEventArgs e)
    {
        _bounds.IsTarget = false;
    }

    private async void OnDrop(object sender, DragEventArgs e)
    {
        _bounds.IsTarget = false;
        _app.Desk.SelectionWatcher.CancelPendingRead();
        DragOperationDeferral deferral = e.GetDeferral();
        try
        {
            GivenText? given = await GivenText.FromDataPackageAsync(e.DataView);
            if (given is not null)
            {
                _app.Desk.SelectionWatcher.CancelPendingRead();
                _model.Take(given);
            }
        }
        finally
        {
            deferral.Complete();
        }
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _readingPictureLabel.Foreground = ArcTheme.SecondaryBrush(theme);

        Color raised = ArcTheme.Raised(theme);
        _dropMarkFill.Background = new SolidColorBrush(Color.FromArgb(235, raised.R, raised.G, raised.B));
        _dropMarkDashed.Stroke = ArcTheme.BorderStrongBrush(theme);
        _dropMarkIcon.Foreground = ArcTheme.SecondaryBrush(theme);
        _dropMarkText.Foreground = ArcTheme.ForegroundBrush(theme);
    }
}
