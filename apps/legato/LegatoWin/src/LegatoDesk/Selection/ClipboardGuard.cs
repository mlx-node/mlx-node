using System.Runtime.InteropServices;
using System.Text;
using LegatoDesk.Native;

namespace LegatoDesk;

public enum ClipboardCopyOutcome
{
    Text,
    Nothing,
    NotSaved
}

public sealed record ClipboardCopyResult(ClipboardCopyOutcome Outcome, string? Text = null);

public enum ClipboardPasteOutcome
{
    Arrived,
    Sent,
    NotReady,
    NotSaved
}

public enum PasteReadbackState
{
    New,
    Old,
    Unknown,
    Silent
}

/// <summary>
/// Full multi-format Windows clipboard backup, transient write, and safe sequence-checked restore.
/// Guards against concealed password-manager entries, file promises, delayed rendering, and > 20 MB payloads.
/// </summary>
public sealed class ClipboardGuard : IDisposable
{
    public const int MaxBackupBytes = 20_000_000;

    private const string FormatExcludeMonitor = "ExcludeClipboardContentFromMonitorProcessing";
    private const string FormatClipboardViewerIgnore = "Clipboard Viewer Ignore";
    private const string FormatCanIncludeHistory = "CanIncludeInClipboardHistory";
    private const string FormatCanUploadCloud = "CanUploadToCloudClipboard";
    private const string FormatChromiumCustom = "Chromium Web Custom Data";

    private static readonly HashSet<string> FilePromiseFormatNames = new(StringComparer.OrdinalIgnoreCase)
    {
        "FileContents",
        "FileGroupDescriptor",
        "FileGroupDescriptorW"
    };

    private static readonly byte[] EmptySelectionMarkerUtf16 =
        Encoding.Unicode.GetBytes("\"isFromEmptySelection\":true");

    private static readonly uint RegExcludeMonitor = Win32.RegisterClipboardFormatW(FormatExcludeMonitor);
    private static readonly uint RegViewerIgnore = Win32.RegisterClipboardFormatW(FormatClipboardViewerIgnore);
    private static readonly uint RegCanIncludeHistory = Win32.RegisterClipboardFormatW(FormatCanIncludeHistory);
    private static readonly uint RegCanUploadCloud = Win32.RegisterClipboardFormatW(FormatCanUploadCloud);
    private static readonly uint RegChromiumCustom = Win32.RegisterClipboardFormatW(FormatChromiumCustom);

    private sealed record SavedFormat(uint Format, byte[] Data);

    private sealed class SavedClipboard
    {
        public required List<SavedFormat> Formats { get; init; }
    }

    private readonly SemaphoreSlim _gate = new(1, 1);
    private CancellationTokenSource? _lateCopyCts;
    private volatile bool _isTaken;
    private int _uses;

    /// <summary>True while Legato temporarily owns the clipboard for a synthetic copy or paste.</summary>
    public bool IsTaken => _isTaken;

    /// <summary>Monotonically incremented at the end of every Legato clipboard operation.</summary>
    public int Uses => Volatile.Read(ref _uses);

    public static uint SequenceNumber => Win32.GetClipboardSequenceNumber();

    /// <summary>Reads current Unicode text from the clipboard, returning null if concealed or unavailable.</summary>
    public Task<string?> ReadTextAsync(CancellationToken ct = default) =>
        Task.Run(() => ReadTextCore(), ct);

    /// <summary>
    /// Performs a safe synthetic Ctrl+C with full multi-format backup &amp; restore.
    /// Rejects VS Code empty-selection full-line copies via <c>Chromium Web Custom Data</c>.
    /// </summary>
    public async Task<ClipboardCopyResult> CopyAsync(
        Func<Task<bool>> isReady,
        Action sendCopy,
        string? expectedSelection = null,
        CancellationToken ct = default)
    {
        return await AloneAsync(async () =>
        {
            var beforeSeq = SequenceNumber;
            var saved = await Task.Run(SaveClipboardCore, ct).ConfigureAwait(false);
            if (saved is null)
                return new ClipboardCopyResult(ClipboardCopyOutcome.NotSaved);

            if (!await isReady().ConfigureAwait(false) || SequenceNumber != beforeSeq)
                return new ClipboardCopyResult(ClipboardCopyOutcome.Nothing);

            var copied = await WaitForCopyAsync(sendCopy, ct).ConfigureAwait(false);
            if (copied is null)
            {
                if (!string.IsNullOrEmpty(expectedSelection))
                    ScheduleLateCopyUndo(expectedSelection, beforeSeq, saved);
                return new ClipboardCopyResult(ClipboardCopyOutcome.Nothing);
            }

            var isLineOfCaret = await Task.Run(IsVsCodeEmptySelectionCore, CancellationToken.None).ConfigureAwait(false);
            await Task.Run(() => RestoreIfUnchangedCore(saved, copied.Value.Sequence), CancellationToken.None).ConfigureAwait(false);

            if (isLineOfCaret || string.IsNullOrEmpty(copied.Value.Text))
                return new ClipboardCopyResult(ClipboardCopyOutcome.Nothing);

            return new ClipboardCopyResult(ClipboardCopyOutcome.Text, copied.Value.Text);
        }, ct).ConfigureAwait(false);
    }

    /// <summary>
    /// Performs a safe synthetic Ctrl+V: saves clipboard, verifies readiness, writes transient text
    /// excluded from clipboard history/monitors, sends Ctrl+V once, polls readback up to 1s (5s if unchanged),
    /// and restores the original clipboard ONLY if unchanged since our write.
    /// </summary>
    public async Task<ClipboardPasteOutcome> PasteAsync(
        string text,
        Func<Task<bool>> isReady,
        Func<Task<PasteReadbackState>> look,
        Action sendPaste,
        CancellationToken ct = default)
    {
        return await AloneAsync(async () =>
        {
            var beforeSeq = SequenceNumber;
            var saved = await Task.Run(SaveClipboardCore, ct).ConfigureAwait(false);
            if (saved is null)
                return ClipboardPasteOutcome.NotSaved;

            if (!await isReady().ConfigureAwait(false) || SequenceNumber != beforeSeq)
                return ClipboardPasteOutcome.NotReady;

            var wrote = await Task.Run(() => WriteTransientTextCore(text), CancellationToken.None).ConfigureAwait(false);
            if (!wrote)
                return ClipboardPasteOutcome.NotReady;

            var ownSeq = SequenceNumber;
            sendPaste();

            var start = Environment.TickCount64;
            var last = PasteReadbackState.Unknown;

            while (true)
            {
                // Uncancellable short pause so the clipboard is always restored cleanly.
                await Task.Delay(15, CancellationToken.None).ConfigureAwait(false);
                try
                {
                    last = await look().ConfigureAwait(false);
                }
                catch
                {
                    last = PasteReadbackState.Unknown;
                }

                if (last == PasteReadbackState.New)
                    break;

                var limitMs = last is PasteReadbackState.Old or PasteReadbackState.Silent ? 5000L : 1000L;
                if (Environment.TickCount64 - start >= limitMs)
                    break;
            }

            await Task.Run(() => RestoreIfUnchangedCore(saved, ownSeq), CancellationToken.None).ConfigureAwait(false);
            return last == PasteReadbackState.New ? ClipboardPasteOutcome.Arrived : ClipboardPasteOutcome.Sent;
        }, ct).ConfigureAwait(false);
    }

    private async Task<T> AloneAsync<T>(Func<Task<T>> work, CancellationToken ct)
    {
        await _gate.WaitAsync(ct).ConfigureAwait(false);
        _isTaken = true;
        CancelLateCopyUndo();
        try
        {
            return await work().ConfigureAwait(false);
        }
        finally
        {
            Interlocked.Increment(ref _uses);
            _isTaken = false;
            _gate.Release();
        }
    }

    private static async Task<(string? Text, uint Sequence)?> WaitForCopyAsync(Action sendCopy, CancellationToken ct)
    {
        var beforeSeq = SequenceNumber;
        sendCopy();

        var copyDeadline = Environment.TickCount64 + 400;
        while (SequenceNumber == beforeSeq)
        {
            if (Environment.TickCount64 >= copyDeadline)
                return null;
            await Task.Delay(15, CancellationToken.None).ConfigureAwait(false);
        }

        // Settle: apps sometimes empty clipboard first and populate text a moment later.
        var settleDeadline = Environment.TickCount64 + 400;
        while (true)
        {
            var seenSeq = SequenceNumber;
            await Task.Delay(15, CancellationToken.None).ConfigureAwait(false);
            var text = await Task.Run(ReadTextCore, CancellationToken.None).ConfigureAwait(false);
            if ((text is not null && seenSeq == SequenceNumber) || Environment.TickCount64 >= settleDeadline)
                return (text, seenSeq);
        }
    }

    private void ScheduleLateCopyUndo(string expectedSelection, uint beforeSeq, SavedClipboard saved)
    {
        CancelLateCopyUndo();
        var cts = new CancellationTokenSource();
        _lateCopyCts = cts;
        var token = cts.Token;

        _ = Task.Run(async () =>
        {
            var deadline = Environment.TickCount64 + 2000;
            while (Environment.TickCount64 < deadline && !token.IsCancellationRequested)
            {
                if (Win32.IsKeyDown(Win32.VK_CONTROL)) return;
                await Task.Delay(15, CancellationToken.None).ConfigureAwait(false);
                if (token.IsCancellationRequested) return;

                if (SequenceNumber == beforeSeq) continue;

                var settleDeadline = Environment.TickCount64 + 400;
                string? lateText = null;
                uint lateSeq;
                while (true)
                {
                    lateSeq = SequenceNumber;
                    await Task.Delay(15, CancellationToken.None).ConfigureAwait(false);
                    lateText = ReadTextCore();
                    if ((lateText is not null && lateSeq == SequenceNumber) || Environment.TickCount64 >= settleDeadline)
                        break;
                }

                if (!token.IsCancellationRequested
                    && !Win32.IsKeyDown(Win32.VK_CONTROL)
                    && SequenceNumber == lateSeq
                    && lateText is not null
                    && HasSameSigns(lateText, expectedSelection))
                {
                    Interlocked.Increment(ref _uses);
                    RestoreIfUnchangedCore(saved, lateSeq);
                }
                return;
            }
        });
    }

    private void CancelLateCopyUndo()
    {
        var prev = Interlocked.Exchange(ref _lateCopyCts, null);
        if (prev is not null)
        {
            try { prev.Cancel(); } catch { }
            prev.Dispose();
        }
    }

    private static bool TryOpenClipboard()
    {
        for (var attempt = 0; attempt < 12; attempt++)
        {
            if (Win32.OpenClipboard(0))
                return true;
            Thread.Sleep(5);
        }
        return false;
    }

    private static string? ReadTextCore()
    {
        if (!TryOpenClipboard()) return null;
        try
        {
            if (IsConcealedOpenClipboard()) return null;
            if (!Win32.IsClipboardFormatAvailable(Win32.CF_UNICODETEXT)) return null;

            var handle = Win32.GetClipboardData(Win32.CF_UNICODETEXT);
            if (handle == 0) return null;

            var ptr = Win32.GlobalLock(handle);
            if (ptr == 0) return null;
            try
            {
                return Marshal.PtrToStringUni(ptr);
            }
            finally
            {
                Win32.GlobalUnlock(handle);
            }
        }
        finally
        {
            Win32.CloseClipboard();
        }
    }

    private static bool IsVsCodeEmptySelectionCore()
    {
        if (RegChromiumCustom == 0 || !TryOpenClipboard()) return false;
        try
        {
            if (!Win32.IsClipboardFormatAvailable(RegChromiumCustom)) return false;
            var handle = Win32.GetClipboardData(RegChromiumCustom);
            if (handle == 0) return false;
            var size = (long)Win32.GlobalSize(handle);
            if (size <= 0 || size > MaxBackupBytes) return false;
            var ptr = Win32.GlobalLock(handle);
            if (ptr == 0) return false;
            try
            {
                var bytes = new byte[size];
                Marshal.Copy(ptr, bytes, 0, (int)size);
                return bytes.AsSpan().IndexOf(EmptySelectionMarkerUtf16) >= 0;
            }
            finally
            {
                Win32.GlobalUnlock(handle);
            }
        }
        finally
        {
            Win32.CloseClipboard();
        }
    }

    private static SavedClipboard? SaveClipboardCore()
    {
        if (!TryOpenClipboard()) return null;
        try
        {
            if (IsConcealedOpenClipboard())
                return null;

            var allFormats = new List<uint>();
            uint fmt = 0;
            while ((fmt = Win32.EnumClipboardFormats(fmt)) != 0)
                allFormats.Add(fmt);

            var hasDib = allFormats.Contains(Win32.CF_DIB) || allFormats.Contains(Win32.CF_DIBV5);
            var saved = new List<SavedFormat>(allFormats.Count);
            long totalSize = 0;

            foreach (var format in allFormats)
            {
                var formatName = GetFormatName(format);

                // Refuse file promises (delayed virtual files like Outlook/OneDrive attachments).
                if (formatName is not null && FilePromiseFormatNames.Contains(formatName))
                    return null;

                // Non-HGLOBAL GDI handles cannot be GlobalLocked. If DIB is present, Windows re-synthesizes them.
                if (format is Win32.CF_BITMAP or Win32.CF_PALETTE or Win32.CF_ENHMETAFILE or Win32.CF_METAFILEPICT)
                {
                    if (hasDib && format is Win32.CF_BITMAP or Win32.CF_PALETTE)
                        continue;
                    return null;
                }

                // Skip concealed metadata markers if present with non-concealing values.
                if (format == RegExcludeMonitor || format == RegViewerIgnore)
                    return null;

                var hData = Win32.GetClipboardData(format);
                // Delayed rendering failed or app refused to materialize data -> do not destroy clipboard.
                if (hData == 0)
                    return null;

                var byteLen = (long)Win32.GlobalSize(hData);
                if (byteLen < 0 || totalSize + byteLen > MaxBackupBytes)
                    return null;

                byte[] copy;
                if (byteLen == 0)
                {
                    copy = [];
                }
                else
                {
                    var ptr = Win32.GlobalLock(hData);
                    if (ptr == 0) return null;
                    try
                    {
                        copy = new byte[byteLen];
                        Marshal.Copy(ptr, copy, 0, (int)byteLen);
                    }
                    finally
                    {
                        Win32.GlobalUnlock(hData);
                    }
                }

                totalSize += copy.Length;
                saved.Add(new SavedFormat(format, copy));
            }

            return new SavedClipboard { Formats = saved };
        }
        finally
        {
            Win32.CloseClipboard();
        }
    }

    private static bool IsConcealedOpenClipboard()
    {
        if (RegExcludeMonitor != 0 && Win32.IsClipboardFormatAvailable(RegExcludeMonitor))
            return true;

        if (RegViewerIgnore != 0 && Win32.IsClipboardFormatAvailable(RegViewerIgnore))
            return true;

        if (RegCanIncludeHistory != 0 && Win32.IsClipboardFormatAvailable(RegCanIncludeHistory))
        {
            var hData = Win32.GetClipboardData(RegCanIncludeHistory);
            if (hData == 0) return true;
            var size = (long)Win32.GlobalSize(hData);
            if (size >= 4)
            {
                var ptr = Win32.GlobalLock(hData);
                if (ptr != 0)
                {
                    try
                    {
                        var val = Marshal.ReadInt32(ptr);
                        if (val == 0) return true;
                    }
                    finally
                    {
                        Win32.GlobalUnlock(hData);
                    }
                }
            }
        }

        return false;
    }

    private static bool WriteTransientTextCore(string text)
    {
        if (!TryOpenClipboard()) return false;
        try
        {
            if (!Win32.EmptyClipboard()) return false;

            // Write CF_UNICODETEXT (null-terminated UTF-16LE).
            var textBytes = Encoding.Unicode.GetBytes(text + "\0");
            if (!SetClipboardBytes(Win32.CF_UNICODETEXT, textBytes))
                return false;

            // Mark transient so Windows Clipboard History, Cloud Sync, and clipboard managers ignore it.
            var zeroDword = BitConverter.GetBytes(0u);
            var oneDword = BitConverter.GetBytes(1u);
            if (RegExcludeMonitor != 0) SetClipboardBytes(RegExcludeMonitor, oneDword);
            if (RegCanIncludeHistory != 0) SetClipboardBytes(RegCanIncludeHistory, zeroDword);
            if (RegCanUploadCloud != 0) SetClipboardBytes(RegCanUploadCloud, zeroDword);
            if (RegViewerIgnore != 0) SetClipboardBytes(RegViewerIgnore, [0]);

            return true;
        }
        finally
        {
            Win32.CloseClipboard();
        }
    }

    private static void RestoreIfUnchangedCore(SavedClipboard saved, uint expectedSequence)
    {
        if (Win32.GetClipboardSequenceNumber() != expectedSequence)
            return;

        if (!TryOpenClipboard()) return;
        try
        {
            // Re-check sequence inside clipboard lock to eliminate race window.
            if (Win32.GetClipboardSequenceNumber() != expectedSequence)
                return;

            if (!Win32.EmptyClipboard()) return;

            foreach (var entry in saved.Formats)
                SetClipboardBytes(entry.Format, entry.Data);
        }
        finally
        {
            Win32.CloseClipboard();
        }
    }

    private static bool SetClipboardBytes(uint format, byte[] data)
    {
        var allocSize = Math.Max(1, data.Length);
        var hMem = Win32.GlobalAlloc(Win32.GMEM_MOVEABLE | Win32.GMEM_ZEROINIT, (nuint)allocSize);
        if (hMem == 0) return false;

        var ptr = Win32.GlobalLock(hMem);
        if (ptr == 0)
        {
            Win32.GlobalFree(hMem);
            return false;
        }

        try
        {
            if (data.Length > 0)
                Marshal.Copy(data, 0, ptr, data.Length);
        }
        finally
        {
            Win32.GlobalUnlock(hMem);
        }

        if (Win32.SetClipboardData(format, hMem) == 0)
        {
            Win32.GlobalFree(hMem);
            return false;
        }

        return true;
    }

    private static string? GetFormatName(uint format)
    {
        if (format < 0xC000) return null;
        var sb = new StringBuilder(256);
        var len = Win32.GetClipboardFormatNameW(format, sb, sb.Capacity);
        return len > 0 ? sb.ToString(0, len) : null;
    }

    /// <summary>Compares two strings ignoring whitespace and list bullet glyphs (matching macOS <c>hasSameSigns</c>).</summary>
    public static bool HasSameSigns(string a, string b)
    {
        var i = 0;
        var j = 0;
        while (true)
        {
            while (i < a.Length && IsIgnoredSign(a[i])) i++;
            while (j < b.Length && IsIgnoredSign(b[j])) j++;
            if (i >= a.Length || j >= b.Length)
                return i >= a.Length && j >= b.Length;
            if (a[i] != b[j]) return false;
            i++;
            j++;
        }
    }

    private static bool IsIgnoredSign(char c) =>
        char.IsWhiteSpace(c) || c is '•' or '◦' or '▪';

    public void Dispose()
    {
        CancelLateCopyUndo();
        _gate.Dispose();
    }
}
