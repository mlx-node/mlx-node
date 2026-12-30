using System.Runtime.InteropServices.WindowsRuntime;
using LegatoCore.Model;
using LegatoCore.Text;
using Windows.Graphics.Imaging;
using Windows.Media.Ocr;
using Windows.Storage.Streams;
using Windows.System.UserProfile;

namespace LegatoDesk;

/// <summary>
/// Implements <see cref="IScreenText"/> using GDI display capture and WinRT <c>Windows.Media.Ocr.OcrEngine</c>,
/// with automatic 2× bicubic upscaling for small/low-DPI captures and paragraph unwrapping via <see cref="Paragraphs"/>.
/// </summary>
public sealed class WinOcr : IScreenText
{
    private const int UpscalePixelThreshold = 1_500_000;
    private const int MaxWidthForRetry = 2400;

    private readonly WindowsSpellChecker? _spellChecker;

    public WinOcr(WindowsSpellChecker? spellChecker = null)
    {
        _spellChecker = spellChecker;
    }

    public IReadOnlyList<MonitorInfo> GetMonitors() => ScreenCapture.GetMonitors();

    public Task<IReadOnlyList<ScreenCaptureResult>> CaptureAllDisplaysAsync(CancellationToken cancellationToken = default) =>
        ScreenCapture.CaptureAllDisplaysAsync(cancellationToken);

    public Task<ScreenCaptureResult?> CaptureDisplayAsync(nint monitorHandle, CancellationToken cancellationToken = default) =>
        ScreenCapture.CaptureDisplayAsync(monitorHandle, cancellationToken);

    public ScreenCaptureResult Crop(ScreenCaptureResult source, RectF region) =>
        ScreenCapture.Crop(source, region);

    public async Task<string> RecognizeFileAsync(string filePath, CancellationToken cancellationToken = default)
    {
        var capture = await ScreenCapture.DecodeImageFileAsync(filePath, cancellationToken).ConfigureAwait(false);
        return await RecognizeAsync(capture, cancellationToken).ConfigureAwait(false);
    }

    public async Task<string> RecognizeEncodedImageAsync(byte[] imageBytes, CancellationToken cancellationToken = default)
    {
        var capture = await ScreenCapture.DecodeEncodedImageAsync(imageBytes, cancellationToken).ConfigureAwait(false);
        return await RecognizeAsync(capture, cancellationToken).ConfigureAwait(false);
    }

    public async Task<string> RecognizeAsync(ScreenCaptureResult capture, CancellationToken cancellationToken = default)
    {
        if (capture.Width <= 0 || capture.Height <= 0 || capture.BgraPixels.Length < capture.Width * capture.Height * 4)
            throw new PictureProblemException(PictureProblemKind.NoText);

        var engines = CreateCandidateEngines();
        if (engines.Count == 0)
            throw new PictureProblemException(PictureProblemKind.Failed, "No Windows OCR language pack is installed.");

        cancellationToken.ThrowIfCancellationRequested();

        try
        {
            var rawText = await RecognizeWithScalingAsync(engines, capture, cancellationToken).ConfigureAwait(false);
            if (string.IsNullOrWhiteSpace(rawText))
                throw new PictureProblemException(PictureProblemKind.NoText);

            var detectedLang = Languages.Detect(rawText) ?? "en";
            var joined = Paragraphs.Join(rawText, word => _spellChecker?.IsKnownWord(word, detectedLang) ?? false);
            if (string.IsNullOrWhiteSpace(joined))
                throw new PictureProblemException(PictureProblemKind.NoText);

            return joined;
        }
        catch (PictureProblemException)
        {
            throw;
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw new PictureProblemException(PictureProblemKind.Failed, ex.Message);
        }
    }

    private static List<OcrEngine> CreateCandidateEngines()
    {
        var engines = new List<OcrEngine>();
        var seenTags = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        void TryAdd(OcrEngine? engine)
        {
            if (engine is null) return;
            if (seenTags.Add(engine.RecognizerLanguage.LanguageTag))
                engines.Add(engine);
        }

        TryAdd(OcrEngine.TryCreateFromUserProfileLanguages());

        var available = OcrEngine.AvailableRecognizerLanguages;
        if (available is null || available.Count == 0)
            return engines;

        // Follow the user's Windows preferred language order before falling back to alphabetical OCR packs
        // so e.g. Simplified Chinese isn't misread by an alphabetically earlier Japanese recognizer.
        IReadOnlyList<string>? profileLanguages = null;
        try { profileLanguages = GlobalizationPreferences.Languages; }
        catch { }

        if (profileLanguages is not null)
        {
            foreach (var pref in profileLanguages)
            {
                var match = available.FirstOrDefault(l =>
                    string.Equals(l.LanguageTag, pref, StringComparison.OrdinalIgnoreCase))
                    ?? available.FirstOrDefault(l =>
                        Languages.IsSame(l.LanguageTag, pref));
                if (match is not null && !seenTags.Contains(match.LanguageTag))
                    TryAdd(OcrEngine.TryCreateFromLanguage(match));
            }
        }

        foreach (var lang in available)
        {
            if (!seenTags.Contains(lang.LanguageTag))
                TryAdd(OcrEngine.TryCreateFromLanguage(lang));
        }

        return engines;
    }

    private static async Task<string> RecognizeWithScalingAsync(
        IReadOnlyList<OcrEngine> engines,
        ScreenCaptureResult capture,
        CancellationToken ct)
    {
        var pixelCount = (long)capture.Width * capture.Height;
        var maxDim = (int)OcrEngine.MaxImageDimension;
        var fitsNative = capture.Width <= maxDim && capture.Height <= maxDim;
        var shouldUpscaleFirst = pixelCount <= UpscalePixelThreshold;
        var canNativeRetry = shouldUpscaleFirst && fitsNative;
        var canUpscaleRetry = !shouldUpscaleFirst && capture.Width * 2 <= maxDim && capture.Height * 2 <= maxDim;
        var canDownscaleRetry = !shouldUpscaleFirst && capture.Width > MaxWidthForRetry;

        using var firstBitmap = shouldUpscaleFirst
            ? await ScaleBitmapAsync(capture, 2.0, ct).ConfigureAwait(false)
            : (fitsNative
                ? CreateSoftwareBitmap(capture.BgraPixels, capture.Width, capture.Height)
                : await ScaleBitmapAsync(capture, 1.0, ct).ConfigureAwait(false));

        SoftwareBitmap? nativeBitmap = null;
        SoftwareBitmap? upscaledBitmap = null;
        SoftwareBitmap? downscaledBitmap = null;

        try
        {
            // Exhaust applicable scaling passes for each recognizer in Windows profile order
            // before falling back to lower-priority language packs.
            foreach (var engine in engines)
            {
                var text = await RunEngineAsync(engine, firstBitmap, ct).ConfigureAwait(false);
                if (!string.IsNullOrWhiteSpace(text))
                    return text;

                if (canNativeRetry)
                {
                    nativeBitmap ??= CreateSoftwareBitmap(capture.BgraPixels, capture.Width, capture.Height);
                    text = await RunEngineAsync(engine, nativeBitmap, ct).ConfigureAwait(false);
                    if (!string.IsNullOrWhiteSpace(text))
                        return text;
                }

                if (canUpscaleRetry)
                {
                    upscaledBitmap ??= await ScaleBitmapAsync(capture, 2.0, ct).ConfigureAwait(false);
                    text = await RunEngineAsync(engine, upscaledBitmap, ct).ConfigureAwait(false);
                    if (!string.IsNullOrWhiteSpace(text))
                        return text;
                }

                if (canDownscaleRetry)
                {
                    downscaledBitmap ??= await ScaleBitmapAsync(capture, (double)MaxWidthForRetry / capture.Width, ct).ConfigureAwait(false);
                    text = await RunEngineAsync(engine, downscaledBitmap, ct).ConfigureAwait(false);
                    if (!string.IsNullOrWhiteSpace(text))
                        return text;
                }
            }

            return "";
        }
        finally
        {
            nativeBitmap?.Dispose();
            upscaledBitmap?.Dispose();
            downscaledBitmap?.Dispose();
        }
    }

    private static async Task<string> RunEngineAsync(OcrEngine engine, SoftwareBitmap bitmap, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        var result = await engine.RecognizeAsync(bitmap);
        if (result is null || result.Lines is null || result.Lines.Count == 0)
            return "";

        // Reconstruct reading order by line bounding box (top-to-bottom, then left-to-right within same line band).
        var ordered = result.Lines
            .Select(line => (Line: line, Bounds: ComputeLineBounds(line)))
            .Where(item => !string.IsNullOrWhiteSpace(item.Line.Text))
            .OrderBy(item => item.Bounds.Y)
            .ThenBy(item => item.Bounds.X)
            .ToList();

        if (ordered.Count == 0) return "";

        var lines = new List<string>(ordered.Count);
        foreach (var item in ordered)
        {
            var lineText = FormatLine(item.Line);
            if (!string.IsNullOrWhiteSpace(lineText))
                lines.Add(lineText);
        }

        return string.Join('\n', lines);
    }

    private static RectF ComputeLineBounds(OcrLine line)
    {
        if (line.Words is null || line.Words.Count == 0)
            return new RectF(0, 0, 0, 0);

        var minX = double.MaxValue;
        var minY = double.MaxValue;
        var maxX = double.MinValue;
        var maxY = double.MinValue;

        foreach (var word in line.Words)
        {
            var r = word.BoundingRect;
            if (r.X < minX) minX = r.X;
            if (r.Y < minY) minY = r.Y;
            if (r.X + r.Width > maxX) maxX = r.X + r.Width;
            if (r.Y + r.Height > maxY) maxY = r.Y + r.Height;
        }

        return new RectF(minX, minY, Math.Max(0, maxX - minX), Math.Max(0, maxY - minY));
    }

    /// <summary>
    /// Windows OCR inserts spaces between every CJK character in <c>OcrLine.Text</c>.
    /// Join adjacent words without spaces when both sides are CJK/Kana characters.
    /// </summary>
    private static string FormatLine(OcrLine line)
    {
        if (line.Words is null || line.Words.Count == 0)
            return line.Text?.Trim() ?? "";

        var sb = new System.Text.StringBuilder();
        for (var i = 0; i < line.Words.Count; i++)
        {
            var w = line.Words[i].Text;
            if (string.IsNullOrEmpty(w)) continue;
            if (sb.Length > 0)
            {
                var prevChar = sb[^1];
                var nextChar = w[0];
                if (!(IsCjkOrKana(prevChar) && IsCjkOrKana(nextChar)))
                    sb.Append(' ');
            }
            sb.Append(w);
        }
        return sb.ToString().Trim();
    }

    private static bool IsCjkOrKana(char c) =>
        c is (>= '\u2E80' and <= '\u30FF')
            or (>= '\u31F0' and <= '\u31FF')
            or (>= '\u3400' and <= '\u4DBF')
            or (>= '\u4E00' and <= '\u9FFF')
            or (>= '\uF900' and <= '\uFAFF')
            or (>= '\uFF01' and <= '\uFF60');

    private static SoftwareBitmap CreateSoftwareBitmap(byte[] bgraPixels, int width, int height)
    {
        var bmp = new SoftwareBitmap(BitmapPixelFormat.Bgra8, width, height, BitmapAlphaMode.Premultiplied);
        bmp.CopyFromBuffer(bgraPixels.AsBuffer());
        return bmp;
    }

    private static async Task<SoftwareBitmap> ScaleBitmapAsync(ScreenCaptureResult capture, double factor, CancellationToken ct)
    {
        var maxDim = (double)OcrEngine.MaxImageDimension;
        var maxUniformFactor = Math.Min(maxDim / capture.Width, maxDim / capture.Height);
        var effectiveFactor = Math.Min(factor, maxUniformFactor);
        var scaledW = Math.Clamp((uint)Math.Round(capture.Width * effectiveFactor), 1u, (uint)maxDim);
        var scaledH = Math.Clamp((uint)Math.Round(capture.Height * effectiveFactor), 1u, (uint)maxDim);

        ct.ThrowIfCancellationRequested();

        // Encode raw BGRA into an in-memory BMP (uncompressed, fast) and decode with bicubic scaling.
        using var stream = new InMemoryRandomAccessStream();
        var encoder = await BitmapEncoder.CreateAsync(BitmapEncoder.BmpEncoderId, stream);
        encoder.SetPixelData(
            BitmapPixelFormat.Bgra8,
            BitmapAlphaMode.Premultiplied,
            (uint)capture.Width,
            (uint)capture.Height,
            96.0,
            96.0,
            capture.BgraPixels);
        await encoder.FlushAsync();

        stream.Seek(0);
        var decoder = await BitmapDecoder.CreateAsync(stream);
        var transform = new BitmapTransform
        {
            ScaledWidth = scaledW,
            ScaledHeight = scaledH,
            InterpolationMode = BitmapInterpolationMode.Cubic
        };

        return await decoder.GetSoftwareBitmapAsync(
            BitmapPixelFormat.Bgra8,
            BitmapAlphaMode.Premultiplied,
            transform,
            ExifOrientationMode.IgnoreExifOrientation,
            ColorManagementMode.DoNotColorManage);
    }
}
