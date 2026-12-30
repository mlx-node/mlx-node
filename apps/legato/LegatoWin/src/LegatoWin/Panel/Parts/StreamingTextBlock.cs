#nullable enable

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.Design;
using Microsoft.UI.Input;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Documents;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Windows.ApplicationModel.DataTransfer;
using Windows.System;
using Windows.UI;
using Windows.UI.Core;
using Windows.UI.Text;
using CoreTextRange = LegatoCore.Model.TextRange;
using XamlTextRange = Microsoft.UI.Xaml.Documents.TextRange;

namespace LegatoWin.Panel;

/// <summary>
/// Rich selectable panel text control supporting:
/// - 140ms per-chunk streaming token fade-in (respecting ReduceMotion)
/// - Inter-Regular at user TextSize (12..27pt) with generous line spacing (+5px)
/// - Spoken-word background highlight (Foreground @ 14%) during TTS
/// - Diff mode (removed in Danger + strikethrough; added in Success + green tint; \u2009 thin space)
/// - Clean partial/full copy stripping removed diff words &amp; thin spaces.
/// Ported 1:1 from LegatoMac/Panel/Parts/ReadingText.swift.
/// </summary>
public sealed class StreamingTextBlock : UserControl
{
    public const double FadeDurationSeconds = 0.14;
    public const double LineSpacingExtra = 5.0;

    private readonly RichTextBlock _rtb;
    private readonly Paragraph _paragraph;
    private readonly List<(Run Run, int Start, int Length)> _runMap = new();
    private readonly List<(Run Run, double StartSeconds)> _fadingRuns = new();
    private readonly Stopwatch _clock = Stopwatch.StartNew();

    private string _text = string.Empty;
    private IReadOnlyList<DiffPiece> _pieces = [];
    private ShownChanges? _changes;
    private string _flatShownText = string.Empty;
    private double _textSize = 15.0;
    private CoreTextRange? _wordRange;
    private bool _isLive;
    private bool _isOld;
    private string _label = "Answer";
    private bool _isFadingLoopActive;

    public RichTextBlock InnerRichTextBlock => _rtb;

    public bool HasSelection => !_isOld && !string.IsNullOrEmpty(_rtb.SelectedText);

    public static double LineHeightFor(double fontSize) => Math.Ceiling(fontSize * 1.25) + LineSpacingExtra;

    public StreamingTextBlock()
    {
        _paragraph = new Paragraph();

        _rtb = new RichTextBlock
        {
            FontFamily = ArcFonts.UiRegular,
            FontSize = _textSize,
            LineHeight = LineHeightFor(_textSize),
            TextWrapping = TextWrapping.Wrap,
            TextReadingOrder = TextReadingOrder.DetectFromContent,
            IsTextSelectionEnabled = true,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            UseSystemFocusVisuals = false,
        };
        _rtb.Blocks.Add(_paragraph);
        _rtb.AddHandler(UIElement.PreviewKeyDownEvent, new KeyEventHandler(OnPreviewKeyDown), true);

        Content = _rtb;
        HorizontalAlignment = HorizontalAlignment.Stretch;
        IsTabStop = false;

        ActualThemeChanged += (_, _) => RebuildAll();
        Unloaded += (_, _) => StopFadeLoop();
        ApplyBaseStyle();
    }

    /// <summary>Updates the displayed text, diff pieces, typography, spoken-word range, and live-streaming state.</summary>
    public void Update(
        string text,
        IReadOnlyList<DiffPiece>? pieces,
        double textSize,
        string? language,
        CoreTextRange? spokenWord,
        bool isLive,
        bool isOld,
        string label)
    {
        IReadOnlyList<DiffPiece> nextPieces = pieces ?? [];
        bool diffChanged = !PiecesEqual(_pieces, nextPieces);
        bool sizeChanged = Math.Abs(_textSize - textSize) > 0.05;
        bool oldChanged = _isOld != isOld;

        _textSize = textSize;
        _isLive = isLive;
        _isOld = isOld;
        _label = label;

        if (!string.IsNullOrWhiteSpace(language))
        {
            try { _rtb.Language = language; }
            catch { }
        }

        if (oldChanged)
        {
            _rtb.IsTextSelectionEnabled = !isOld;
            Opacity = isOld ? 0.45 : 1.0;
            if (isOld)
            {
                _rtb.Select(_rtb.ContentStart, _rtb.ContentStart);
            }
        }

        if (sizeChanged)
        {
            ApplyBaseStyle();
        }

        if (nextPieces.Count > 0)
        {
            if (diffChanged || sizeChanged || _changes is null)
            {
                _text = text;
                _pieces = nextPieces;
                _changes = new ShownChanges(nextPieces);
                RebuildDiff();
            }
        }
        else
        {
            bool wasDiff = _changes is not null;
            _changes = null;
            _pieces = [];

            if (wasDiff || sizeChanged)
            {
                _text = text;
                RebuildPlain();
            }
            else if (!string.Equals(_text, text, StringComparison.Ordinal))
            {
                if (isLive && _text.Length > 0 && text.Length > _text.Length &&
                    text.StartsWith(_text, StringComparison.Ordinal))
                {
                    string chunk = text[_text.Length..];
                    int startOffset = _text.Length;
                    _text = text;
                    _flatShownText = text;
                    AppendLiveChunk(chunk, startOffset);
                }
                else
                {
                    _text = text;
                    RebuildPlain();
                }
            }
        }

        UpdateSpokenWordHighlight(spokenWord);
        AutomationProperties.SetName(_rtb, label);
    }

    /// <summary>
    /// Returns the currently selected text, stripping removed diff words and thin spaces when in diff mode.
    /// Returns empty string if nothing is selected.
    /// </summary>
    public string GetCleanSelectedText()
    {
        if (!HasSelection) return string.Empty;
        string rawSelected = _rtb.SelectedText;
        if (_changes is null) return rawSelected;

        if (TryGetSelectedUtf16Range(out CoreTextRange range))
        {
            string cleaned = _changes.NewText([range]);
            return cleaned;
        }

        // Fallback: locate selected substring in flat shown text.
        if (!string.IsNullOrEmpty(_flatShownText))
        {
            int idx = _flatShownText.IndexOf(rawSelected, StringComparison.Ordinal);
            if (idx >= 0)
            {
                return _changes.NewText([new CoreTextRange(idx, rawSelected.Length)]);
            }
        }

        return rawSelected.Replace("\u2009", string.Empty, StringComparison.Ordinal);
    }

    /// <summary>Copies the clean selected text to the Windows clipboard. Returns true if text was copied.</summary>
    public bool CopySelectionToClipboard()
    {
        if (!HasSelection) return false;
        string textToCopy = GetCleanSelectedText();
        if (string.IsNullOrEmpty(textToCopy))
        {
            // Selection covered only removed diff words; fall back to raw selected text stripped of thin space.
            textToCopy = _rtb.SelectedText.Replace("\u2009", string.Empty, StringComparison.Ordinal);
        }

        try
        {
            var pkg = new DataPackage();
            pkg.SetText(textToCopy);
            Clipboard.SetContent(pkg);
            Clipboard.Flush();
            return true;
        }
        catch
        {
            return false;
        }
    }

    private void OnPreviewKeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (_changes is null || !HasSelection) return;
        bool ctrl = (InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Control) & CoreVirtualKeyStates.Down) == CoreVirtualKeyStates.Down;
        bool alt = (InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Menu) & CoreVirtualKeyStates.Down) == CoreVirtualKeyStates.Down;
        if (ctrl && !alt && e.Key == VirtualKey.C)
        {
            CopySelectionToClipboard();
            e.Handled = true;
        }
    }

    private bool TryGetSelectedUtf16Range(out CoreTextRange range)
    {
        range = default;
        if (_rtb.SelectionStart is not { } startPtr || _rtb.SelectionEnd is not { } endPtr)
            return false;

        int? startPos = PointerToOffset(startPtr);
        int? endPos = PointerToOffset(endPtr);
        if (!startPos.HasValue || !endPos.HasValue) return false;

        int a = Math.Min(startPos.Value, endPos.Value);
        int b = Math.Max(startPos.Value, endPos.Value);
        if (b <= a) return false;

        range = new CoreTextRange(a, b - a);
        return true;
    }

    private int? PointerToOffset(TextPointer ptr)
    {
        if (ptr.Parent is Run run)
        {
            foreach (var (r, start, len) in _runMap)
            {
                if (ReferenceEquals(r, run))
                {
                    return start + Math.Clamp(ptr.Offset, 0, len);
                }
            }
        }
        return null;
    }

    private void ApplyBaseStyle()
    {
        _rtb.FontFamily = ArcFonts.UiRegular;
        _rtb.FontSize = _textSize;
        _rtb.LineHeight = LineHeightFor(_textSize);
        _rtb.Foreground = ArcTheme.ForegroundBrush(ActualTheme);
    }

    private void RebuildAll()
    {
        ApplyBaseStyle();
        if (_changes is not null)
        {
            RebuildDiff();
        }
        else
        {
            RebuildPlain();
        }
        UpdateSpokenWordHighlight(_wordRange, force: true);
    }

    private void RebuildPlain()
    {
        StopFadeLoop();
        _paragraph.Inlines.Clear();
        _runMap.Clear();
        _rtb.TextHighlighters.Clear();
        _flatShownText = _text;

        if (!string.IsNullOrEmpty(_text))
        {
            var run = new Run
            {
                Text = _text,
                Foreground = ArcTheme.ForegroundBrush(ActualTheme),
            };
            _paragraph.Inlines.Add(run);
            _runMap.Add((run, 0, _text.Length));
        }
    }

    private void AppendLiveChunk(string chunk, int startOffset)
    {
        Color fg = ArcTheme.Foreground(ActualTheme);
        bool animate = !ArcMotion.ReduceMotion;

        var run = new Run
        {
            Text = chunk,
            Foreground = new SolidColorBrush(animate ? Color.FromArgb(0, fg.R, fg.G, fg.B) : fg),
        };
        _paragraph.Inlines.Add(run);
        _runMap.Add((run, startOffset, chunk.Length));

        if (animate)
        {
            _fadingRuns.Add((run, _clock.Elapsed.TotalSeconds));
            StartFadeLoop();
        }
    }

    private void RebuildDiff()
    {
        StopFadeLoop();
        _paragraph.Inlines.Clear();
        _runMap.Clear();
        _rtb.TextHighlighters.Clear();

        if (_changes is null)
        {
            _flatShownText = string.Empty;
            return;
        }

        ElementTheme theme = ActualTheme;
        SolidColorBrush normalBrush = ArcTheme.ForegroundBrush(theme);
        SolidColorBrush dangerBrush = ArcTheme.DangerBrush(theme);
        SolidColorBrush successBrush = ArcTheme.SuccessBrush(theme);
        SolidColorBrush addedBg = ArcTone.Success.FillBrush(theme);

        var addedHighlighter = new TextHighlighter
        {
            Background = addedBg,
            Foreground = successBrush,
        };

        var sb = new System.Text.StringBuilder();
        int offset = 0;

        foreach (ShownChanges.Part part in _changes.Parts)
        {
            if (string.IsNullOrEmpty(part.Text)) continue;

            var run = new Run { Text = part.Text };
            switch (part.Change)
            {
                case DiffChange.Removed:
                    run.Foreground = dangerBrush;
                    run.TextDecorations = TextDecorations.Strikethrough;
                    break;
                case DiffChange.Added:
                    run.Foreground = successBrush;
                    addedHighlighter.Ranges.Add(new XamlTextRange
                    {
                        StartIndex = offset,
                        Length = part.Text.Length,
                    });
                    break;
                default:
                    run.Foreground = normalBrush;
                    break;
            }

            _paragraph.Inlines.Add(run);
            _runMap.Add((run, offset, part.Text.Length));
            sb.Append(part.Text);
            offset += part.Text.Length;
        }

        _flatShownText = sb.ToString();
        if (addedHighlighter.Ranges.Count > 0)
        {
            _rtb.TextHighlighters.Add(addedHighlighter);
        }
    }

    private void UpdateSpokenWordHighlight(CoreTextRange? word, bool force = false)
    {
        if (!force && _wordRange == word) return;
        _wordRange = word;

        // Diff mode manages its own TextHighlighters; word highlight only applies in plain mode.
        if (_changes is not null) return;

        _rtb.TextHighlighters.Clear();
        if (word is not { Length: > 0 } w || w.Location < 0 || w.End > _flatShownText.Length)
        {
            return;
        }

        Color fg = ArcTheme.Foreground(ActualTheme);
        Color wordGround = Color.FromArgb((byte)Math.Round(0.14 * 255), fg.R, fg.G, fg.B);

        var highlighter = new TextHighlighter
        {
            Background = new SolidColorBrush(wordGround),
            Foreground = ArcTheme.ForegroundBrush(ActualTheme),
        };
        highlighter.Ranges.Add(new XamlTextRange
        {
            StartIndex = w.Location,
            Length = w.Length,
        });
        _rtb.TextHighlighters.Add(highlighter);
    }

    private void StartFadeLoop()
    {
        if (_isFadingLoopActive) return;
        _isFadingLoopActive = true;
        CompositionTarget.Rendering += OnFadeTick;
    }

    private void StopFadeLoop()
    {
        if (_isFadingLoopActive)
        {
            _isFadingLoopActive = false;
            CompositionTarget.Rendering -= OnFadeTick;
        }
        _fadingRuns.Clear();
    }

    private void OnFadeTick(object? sender, object e)
    {
        if (_fadingRuns.Count == 0)
        {
            StopFadeLoop();
            return;
        }

        double now = _clock.Elapsed.TotalSeconds;
        Color fg = ArcTheme.Foreground(ActualTheme);

        for (int i = _fadingRuns.Count - 1; i >= 0; i--)
        {
            var (run, start) = _fadingRuns[i];
            double progress = (now - start) / FadeDurationSeconds;
            if (progress >= 1.0)
            {
                run.Foreground = new SolidColorBrush(fg);
                _fadingRuns.RemoveAt(i);
            }
            else
            {
                byte alpha = (byte)Math.Clamp(Math.Round(progress * 255.0), 0, 255);
                run.Foreground = new SolidColorBrush(Color.FromArgb(alpha, fg.R, fg.G, fg.B));
            }
        }

        if (_fadingRuns.Count == 0)
        {
            StopFadeLoop();
        }
    }

    private static bool PiecesEqual(IReadOnlyList<DiffPiece> a, IReadOnlyList<DiffPiece> b)
    {
        if (ReferenceEquals(a, b)) return true;
        if (a.Count != b.Count) return false;
        for (int i = 0; i < a.Count; i++)
        {
            if (a[i] != b[i]) return false;
        }
        return true;
    }
}
