#nullable enable

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Xml.Linq;
using LegatoDesk;
using Windows.ApplicationModel.DataTransfer;
using Windows.Storage;
using Windows.Storage.Streams;

namespace LegatoWin.Panel;

public enum GivenTextKind
{
    Text,
    PictureBytes,
    ScreenCapture,
    File,
}

/// <summary>
/// Classifies and extracts text, images, or files pasted from the Windows clipboard or dropped onto the panel.
/// Ported 1:1 from LegatoMac/Panel/Model/GivenText.swift.
/// </summary>
public sealed record GivenText(
    GivenTextKind Kind,
    string? Text = null,
    byte[]? ImageBytes = null,
    ScreenCaptureResult? Capture = null,
    string? FilePath = null)
{
    public static GivenText FromText(string text) => new(GivenTextKind.Text, Text: text);
    public static GivenText FromPictureBytes(byte[] bytes) => new(GivenTextKind.PictureBytes, ImageBytes: bytes);
    public static GivenText FromCapture(ScreenCaptureResult capture) => new(GivenTextKind.ScreenCapture, Capture: capture);
    public static GivenText FromFile(string path) => new(GivenTextKind.File, FilePath: path);

    /// <summary>Quick synchronous check for DragOver to determine if Legato can accept the dragged payload.</summary>
    public static bool CanAcceptDrag(DataPackageView? data)
    {
        if (data is null) return false;
        return data.Contains(StandardDataFormats.StorageItems) ||
               data.Contains(StandardDataFormats.Bitmap) ||
               data.Contains(StandardDataFormats.Text);
    }

    /// <summary>Reads and classifies the current Windows clipboard content.</summary>
    public static async Task<GivenText?> FromClipboardAsync()
    {
        try
        {
            DataPackageView data = Clipboard.GetContent();
            return await FromDataPackageAsync(data).ConfigureAwait(false);
        }
        catch
        {
            return null;
        }
    }

    /// <summary>Reads and classifies a clipboard or drag-and-drop <see cref="DataPackageView"/>.</summary>
    public static async Task<GivenText?> FromDataPackageAsync(DataPackageView? data)
    {
        if (data is null) return null;

        // 1. Storage files first: a copied file also carries its filename as plain text.
        if (data.Contains(StandardDataFormats.StorageItems))
        {
            try
            {
                IReadOnlyList<IStorageItem> items = await data.GetStorageItemsAsync();
                foreach (IStorageItem item in items)
                {
                    if (item is StorageFile file && !string.IsNullOrWhiteSpace(file.Path))
                    {
                        return FromFile(file.Path);
                    }
                }
            }
            catch
            {
                // Fall through to text/bitmap checks.
            }
        }

        string? text = null;
        if (data.Contains(StandardDataFormats.Text))
        {
            try
            {
                string raw = await data.GetTextAsync();
                if (!string.IsNullOrWhiteSpace(raw))
                {
                    text = raw;
                }
            }
            catch
            {
            }
        }

        // 2. Non-URL text takes precedence over bitmap (e.g. rich text copied with preview image).
        if (text is not null && !IsAddress(text))
        {
            return FromText(text);
        }

        // 3. Bitmap (a web image copy often comes with its URL as the text).
        if (data.Contains(StandardDataFormats.Bitmap))
        {
            try
            {
                RandomAccessStreamReference? bmpRef = await data.GetBitmapAsync();
                if (bmpRef is not null)
                {
                    using IRandomAccessStreamWithContentType stream = await bmpRef.OpenReadAsync();
                    ulong size = stream.Size;
                    if (size > 0 && size <= 64 * 1024 * 1024)
                    {
                        var bytes = new byte[size];
                        using var reader = new DataReader(stream.GetInputStreamAt(0));
                        await reader.LoadAsync((uint)size);
                        reader.ReadBytes(bytes);
                        return FromPictureBytes(bytes);
                    }
                }
            }
            catch
            {
            }
        }

        // 4. Fall back to URL text if no bitmap was readable.
        return text is not null ? FromText(text) : null;
    }

    private static bool IsAddress(string text)
    {
        foreach (char ch in text)
        {
            if (char.IsWhiteSpace(ch)) return false;
        }
        return text.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ||
               text.StartsWith("https://", StringComparison.OrdinalIgnoreCase);
    }
}

public enum GivenFileKind
{
    Picture,
    Text,
    Rtf,
    Docx,
    Other,
}

/// <summary>
/// Classifies dropped/pasted files and extracts their plain text (or delegates images to <see cref="IScreenText"/>).
/// </summary>
public static class GivenFile
{
    private static readonly HashSet<string> ImageExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif", ".tif", ".tiff", ".heic", ".heif", ".avif", ".ico",
    };

    private static readonly HashSet<string> TextExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".xml", ".yaml", ".yml", ".toml", ".ini", ".cfg",
        ".log", ".html", ".htm", ".css", ".js", ".ts", ".jsx", ".tsx", ".cs", ".swift", ".py", ".rs", ".go",
        ".java", ".kt", ".c", ".cc", ".cpp", ".h", ".hpp", ".sh", ".ps1", ".sql", ".tex", ".rst", ".srt", ".vtt",
    };

    public static GivenFileKind Classify(string filePath)
    {
        string ext = Path.GetExtension(filePath);
        if (string.IsNullOrEmpty(ext)) return GivenFileKind.Other;
        if (ImageExtensions.Contains(ext)) return GivenFileKind.Picture;
        if (string.Equals(ext, ".rtf", StringComparison.OrdinalIgnoreCase)) return GivenFileKind.Rtf;
        if (string.Equals(ext, ".docx", StringComparison.OrdinalIgnoreCase)) return GivenFileKind.Docx;
        if (TextExtensions.Contains(ext)) return GivenFileKind.Text;
        return GivenFileKind.Other;
    }

    public static async Task<(string? Text, DeskTextWay Way, PanelNotice? Notice)> ReadAsync(
        string filePath,
        IScreenText screenText,
        CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(filePath) || !File.Exists(filePath))
        {
            return (null, DeskTextWay.Typed, PanelNotice.File());
        }

        GivenFileKind kind = Classify(filePath);
        if (kind == GivenFileKind.Picture)
        {
            try
            {
                string ocrText = await screenText.RecognizeFileAsync(filePath, ct).ConfigureAwait(false);
                if (ocrText.Length > DeskLimits.Characters)
                {
                    return (null, DeskTextWay.Picture, PanelNotice.FromSelection(SelectionProblem.TooLong()));
                }
                return (ocrText, DeskTextWay.Picture, null);
            }
            catch (PictureProblemException pex)
            {
                return (null, DeskTextWay.Picture, PanelNotice.FromPicture(pex.Kind));
            }
            catch (OperationCanceledException)
            {
                throw;
            }
            catch
            {
                return (null, DeskTextWay.Picture, PanelNotice.FromPicture(PictureProblemKind.Failed));
            }
        }

        return await Task.Run<(string? Text, DeskTextWay Way, PanelNotice? Notice)>(() =>
        {
            ct.ThrowIfCancellationRequested();

            string? extracted;
            try
            {
                extracted = kind switch
                {
                    GivenFileKind.Text => ReadPlainTextFile(filePath, out bool tooLong) is { } txt
                        ? txt
                        : (tooLong ? "\0TOO_LONG" : null),
                    GivenFileKind.Rtf => ReadRtfFile(filePath),
                    GivenFileKind.Docx => ReadDocxFile(filePath),
                    _ => null,
                };
            }
            catch
            {
                extracted = null;
            }

            if (extracted == "\0TOO_LONG")
            {
                return (null, DeskTextWay.Typed, PanelNotice.FromSelection(SelectionProblem.TooLong()));
            }

            if (string.IsNullOrWhiteSpace(extracted))
            {
                return (null, DeskTextWay.Typed, PanelNotice.File());
            }

            if (extracted.Length > DeskLimits.Characters)
            {
                return (null, DeskTextWay.Typed, PanelNotice.FromSelection(SelectionProblem.TooLong()));
            }

            return (extracted, DeskTextWay.Typed, null);
        }, ct).ConfigureAwait(false);
    }

    private static string? ReadPlainTextFile(string filePath, out bool tooLong)
    {
        tooLong = false;
        const int maxBytes = 4 * DeskLimits.Characters;

        using var stream = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        var buffer = new byte[maxBytes + 1];
        int totalRead = 0;
        while (totalRead < buffer.Length)
        {
            int n = stream.Read(buffer, totalRead, buffer.Length - totalRead);
            if (n == 0) break;
            totalRead += n;
        }

        if (totalRead > maxBytes)
        {
            tooLong = true;
            return null;
        }

        if (totalRead == 0) return null;

        // Detect BOM (UTF-8 / UTF-16 LE / UTF-16 BE)
        if (totalRead >= 3 && buffer[0] == 0xEF && buffer[1] == 0xBB && buffer[2] == 0xBF)
            return Encoding.UTF8.GetString(buffer, 3, totalRead - 3);
        if (totalRead >= 2 && buffer[0] == 0xFF && buffer[1] == 0xFE)
            return Encoding.Unicode.GetString(buffer, 2, totalRead - 2);
        if (totalRead >= 2 && buffer[0] == 0xFE && buffer[1] == 0xFF)
            return Encoding.BigEndianUnicode.GetString(buffer, 2, totalRead - 2);

        // Strict UTF-8 first, then Latin-1 fallback.
        try
        {
            var utf8Strict = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false, throwOnInvalidBytes: true);
            return utf8Strict.GetString(buffer, 0, totalRead);
        }
        catch (DecoderFallbackException)
        {
            return Encoding.Latin1.GetString(buffer, 0, totalRead);
        }
    }

    private static string? ReadDocxFile(string filePath)
    {
        using var zip = ZipFile.OpenRead(filePath);
        ZipArchiveEntry? entry = zip.GetEntry("word/document.xml");
        if (entry is null) return null;

        using Stream xmlStream = entry.Open();
        XDocument doc = XDocument.Load(xmlStream);
        XNamespace w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";

        var sb = new StringBuilder();
        foreach (XElement p in doc.Descendants(w + "p"))
        {
            if (sb.Length > 0) sb.Append('\n');
            foreach (XElement node in p.Descendants())
            {
                if (node.Name == w + "t")
                {
                    sb.Append(node.Value);
                }
                else if (node.Name == w + "tab")
                {
                    sb.Append('\t');
                }
                else if (node.Name == w + "br" || node.Name == w + "cr")
                {
                    sb.Append('\n');
                }

                if (sb.Length > DeskLimits.Characters + 16)
                {
                    return sb.ToString();
                }
            }
        }

        return sb.ToString();
    }

    private static string? ReadRtfFile(string filePath)
    {
        string raw = File.ReadAllText(filePath, Encoding.Latin1);
        if (!raw.TrimStart().StartsWith(@"{\rtf", StringComparison.OrdinalIgnoreCase))
            return null;

        var sb = new StringBuilder();
        var skipDestinations = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "fonttbl", "colortbl", "stylesheet", "info", "pict", "object", "header", "footer",
            "headerl", "headerr", "headerf", "footerl", "footerr", "footerf", "fldinst",
            "listtable", "listoverridetable", "revtbl", "rsidtbl", "generator", "themedata", "colorschememapping",
        };

        var stack = new Stack<(int UcSkip, bool Skip)>();
        int ucSkip = 1;
        bool skipGroup = false;
        int i = 0;

        while (i < raw.Length && sb.Length <= DeskLimits.Characters + 16)
        {
            char c = raw[i];
            if (c == '{')
            {
                stack.Push((ucSkip, skipGroup));
                i++;
            }
            else if (c == '}')
            {
                if (stack.Count > 0) (ucSkip, skipGroup) = stack.Pop();
                i++;
            }
            else if (c == '\\')
            {
                i++;
                if (i >= raw.Length) break;
                char next = raw[i];

                if (next is '\\' or '{' or '}')
                {
                    if (!skipGroup) sb.Append(next);
                    i++;
                }
                else if (next == '*')
                {
                    skipGroup = true;
                    i++;
                }
                else if (next == '~')
                {
                    if (!skipGroup) sb.Append('\u00A0');
                    i++;
                }
                else if (next == '-' || next == '_')
                {
                    if (!skipGroup) sb.Append('-');
                    i++;
                }
                else if (next == '\r' || next == '\n')
                {
                    if (!skipGroup) sb.Append('\n');
                    i++;
                }
                else if (next == '\'' && i + 2 < raw.Length)
                {
                    if (!skipGroup && byte.TryParse(raw.AsSpan(i + 1, 2), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out byte b))
                    {
                        sb.Append((char)b);
                    }
                    i += 3;
                }
                else if (char.IsAsciiLetter(next))
                {
                    int start = i;
                    while (i < raw.Length && char.IsAsciiLetter(raw[i])) i++;
                    string word = raw[start..i];

                    int? param = null;
                    if (i < raw.Length && (raw[i] == '-' || char.IsAsciiDigit(raw[i])))
                    {
                        int pStart = i;
                        if (raw[i] == '-') i++;
                        while (i < raw.Length && char.IsAsciiDigit(raw[i])) i++;
                        if (int.TryParse(raw.AsSpan(pStart, i - pStart), NumberStyles.Integer, CultureInfo.InvariantCulture, out int val))
                            param = val;
                    }

                    // Consume optional single space delimiter after control word.
                    if (i < raw.Length && raw[i] == ' ') i++;

                    if (skipDestinations.Contains(word))
                    {
                        skipGroup = true;
                    }
                    else if (word == "uc" && param.HasValue)
                    {
                        ucSkip = Math.Max(0, param.Value);
                    }
                    else if (word == "u" && param.HasValue)
                    {
                        int code = param.Value < 0 ? param.Value + 65536 : param.Value;
                        if (!skipGroup) sb.Append((char)code);
                        // Skip ucSkip fallback characters.
                        int toSkip = ucSkip;
                        while (toSkip > 0 && i < raw.Length && raw[i] != '{' && raw[i] != '}')
                        {
                            if (raw[i] == '\\' && i + 3 < raw.Length && raw[i + 1] == '\'')
                                i += 4;
                            else
                                i++;
                            toSkip--;
                        }
                    }
                    else if (!skipGroup)
                    {
                        switch (word)
                        {
                            case "par":
                            case "line":
                                sb.Append('\n');
                                break;
                            case "tab":
                                sb.Append('\t');
                                break;
                            case "emdash":
                                sb.Append('—');
                                break;
                            case "endash":
                                sb.Append('–');
                                break;
                            case "lquote":
                                sb.Append('‘');
                                break;
                            case "rquote":
                                sb.Append('’');
                                break;
                            case "ldblquote":
                                sb.Append('“');
                                break;
                            case "rdblquote":
                                sb.Append('”');
                                break;
                        }
                    }
                }
                else
                {
                    i++;
                }
            }
            else if (c == '\r' || c == '\n')
            {
                i++;
            }
            else
            {
                if (!skipGroup) sb.Append(c);
                i++;
            }
        }

        return sb.ToString().Trim();
    }
}
