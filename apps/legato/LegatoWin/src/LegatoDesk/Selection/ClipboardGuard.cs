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
        Task.Run(() => ReadTextAndSequenceCore().Text, ct);

    /// <summary>Atomically reads current Unicode text and clipboard sequence (before and after GetClipboardData for delayed rendering) under a single clipboard lock.</summary>
    public Task<(string? Text, uint SeqBefore, uint SeqAfter, bool Opened)> ReadTextAndSequenceAsync(CancellationToken ct = default) =>
        Task.Run(ReadTextAndSequenceCore, ct);

    /// <summary>
    /// Atomically writes <paramref name="text"/> as <c>CF_UNICODETEXT</c> under <see cref="_gate"/> and the Win32
    /// clipboard lock only if <c>GetClipboardSequenceNumber()</c> still equals <paramref name="expectedSequence"/>.
    /// Pre-allocates both the new HGLOBAL and restore HGLOBALs for every backed-up format before clearing so
    /// publication failure never leaves the clipboard erased or incomplete.
    /// </summary>
    public bool TryWriteTextIfUnchanged(string text, uint expectedSequence)
    {
        try
        {
            _gate.Wait();
        }
        catch (ObjectDisposedException)
        {
            return false;
        }

        var modified = false;
        nint ownerHwnd = 0;
        nint hMem = 0;
        List<(uint Format, nint Handle)>? restoreHandles = null;
        try
        {
            if (Win32.GetClipboardSequenceNumber() != expectedSequence)
                return false;

            var textBytes = Encoding.Unicode.GetBytes(text + "\0");
            hMem = AllocateGlobalBytes(textBytes);
            if (hMem == 0)
                return false;

            // Win32 EmptyClipboard requires a non-null owner window for SetClipboardData to succeed reliably.
            ownerHwnd = CreateClipboardOwnerWindow();
            if (ownerHwnd == 0)
                return false;

            if (!TryOpenClipboard(ownerHwnd))
                return false;

            try
            {
                if (Win32.GetClipboardSequenceNumber() != expectedSequence)
                    return false;

                var backup = CaptureOpenClipboardFormats();
                if (backup is null)
                    return false;

                // Pre-allocate native HGLOBALs for every backed-up format BEFORE EmptyClipboard so rollback cannot fail on OOM.
                restoreHandles = new List<(uint Format, nint Handle)>(backup.Formats.Count);
                foreach (var entry in backup.Formats)
                {
                    var hRestore = AllocateGlobalBytes(entry.Data);
                    if (hRestore == 0)
                        return false;
                    restoreHandles.Add((entry.Format, hRestore));
                }

                _isTaken = true;
                CancelLateCopyUndo();

                if (!Win32.EmptyClipboard())
                    return false;

                modified = true;
                if (Win32.SetClipboardData(Win32.CF_UNICODETEXT, hMem) != 0)
                {
                    hMem = 0; // Ownership transferred to Windows clipboard.
                    return true;
                }

                // Publication failed after EmptyClipboard: restore pre-allocated handles under the same lock.
                for (var i = 0; i < restoreHandles.Count; i++)
                {
                    var (fmt, hRestore) = restoreHandles[i];
                    if (Win32.SetClipboardData(fmt, hRestore) != 0)
                        restoreHandles[i] = (fmt, 0); // Ownership transferred back to Windows clipboard.
                }
                return false;
            }
            finally
            {
                Win32.CloseClipboard();
            }
        }
        finally
        {
            if (hMem != 0) Win32.GlobalFree(hMem);
            if (restoreHandles is not null)
            {
                foreach (var (_, hRestore) in restoreHandles)
                {
                    if (hRestore != 0) Win32.GlobalFree(hRestore);
                }
            }
            if (ownerHwnd != 0) Win32.DestroyWindow(ownerHwnd);
            if (modified)
                Interlocked.Increment(ref _uses);
            _isTaken = false;
            _gate.Release();
        }
    }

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
            if (copied.Value.Sequence is { } settledSeq)
                await Task.Run(() => RestoreIfUnchangedCore(saved, settledSeq), CancellationToken.None).ConfigureAwait(false);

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

    private async Task<T> AloneAsync<T>(Func<Task<T>> work, CancellationToken ct, bool cancelLateUndo = true)
    {
        await _gate.WaitAsync(ct).ConfigureAwait(false);
        _isTaken = true;
        if (cancelLateUndo)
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

    private static async Task<(string? Text, uint? Sequence)?> WaitForCopyAsync(Action sendCopy, CancellationToken ct)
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
        // Always sample text and sequence under the same Win32 clipboard lock so we never pair stale text with a newer copy.
        var settleDeadline = Environment.TickCount64 + 400;
        while (true)
        {
            var seenSeq = SequenceNumber;
            await Task.Delay(15, CancellationToken.None).ConfigureAwait(false);
            var (text, seqBefore, seqAfter, opened) = await Task.Run(ReadTextAndSequenceCore, CancellationToken.None).ConfigureAwait(false);
            if (opened && text is not null && seenSeq == seqBefore)
                return (text, seqAfter);
            if (Environment.TickCount64 >= settleDeadline)
                return (text, opened && seenSeq == seqBefore ? seqAfter : null);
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
            try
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
                    uint? lateSeq = null;
                    while (true)
                    {
                        var seenSeq = SequenceNumber;
                        await Task.Delay(15, CancellationToken.None).ConfigureAwait(false);
                        var (text, seqBefore, seqAfter, opened) = ReadTextAndSequenceCore();
                        if (opened && text is not null && seenSeq == seqBefore)
                        {
                            lateText = text;
                            lateSeq = seqAfter;
                            break;
                        }
                        if (Environment.TickCount64 >= settleDeadline)
                        {
                            lateText = text;
                            lateSeq = opened && seenSeq == seqBefore ? seqAfter : null;
                            break;
                        }
                    }

                    if (!token.IsCancellationRequested
                        && !Win32.IsKeyDown(Win32.VK_CONTROL)
                        && lateSeq is { } settledLateSeq
                        && SequenceNumber == settledLateSeq
                        && lateText is not null
                        && HasSameSigns(lateText, expectedSelection))
                    {
                        await AloneAsync(() =>
                        {
                            if (!token.IsCancellationRequested
                                && !Win32.IsKeyDown(Win32.VK_CONTROL)
                                && SequenceNumber == settledLateSeq)
                            {
                                RestoreIfUnchangedCore(saved, settledLateSeq);
                            }
                            return Task.FromResult(true);
                        }, token, cancelLateUndo: false).ConfigureAwait(false);
                    }
                    return;
                }
            }
            catch (OperationCanceledException)
            {
            }
            catch (ObjectDisposedException)
            {
            }
            finally
            {
                if (Interlocked.CompareExchange(ref _lateCopyCts, null, cts) == cts)
                    cts.Dispose();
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

    private static bool TryOpenClipboard(nint ownerHwnd = 0)
    {
        for (var attempt = 0; attempt < 12; attempt++)
        {
            if (Win32.OpenClipboard(ownerHwnd))
                return true;
            Thread.Sleep(5);
        }
        return false;
    }

    private static (string? Text, uint SeqBefore, uint SeqAfter, bool Opened) ReadTextAndSequenceCore()
    {
        if (!TryOpenClipboard()) return (null, 0, 0, false);
        try
        {
            var seqBefore = Win32.GetClipboardSequenceNumber();
            if (IsConcealedOpenClipboard()) return (null, seqBefore, seqBefore, true);
            if (!Win32.IsClipboardFormatAvailable(Win32.CF_UNICODETEXT)) return (null, seqBefore, seqBefore, true);

            var handle = Win32.GetClipboardData(Win32.CF_UNICODETEXT);
            var seqAfter = Win32.GetClipboardSequenceNumber();
            if (handle == 0) return (null, seqBefore, seqAfter, true);

            var ptr = Win32.GlobalLock(handle);
            if (ptr == 0) return (null, seqBefore, seqAfter, true);
            try
            {
                return (Marshal.PtrToStringUni(ptr), seqBefore, seqAfter, true);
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
            return CaptureOpenClipboardFormats();
        }
        finally
        {
            Win32.CloseClipboard();
        }
    }

    private static SavedClipboard? CaptureOpenClipboardFormats()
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

    private static bool IsConcealedOpenClipboard()
    {
        if (RegExcludeMonitor != 0 && Win32.IsClipboardFormatAvailable(RegExcludeMonitor))
            return true;

        if (RegViewerIgnore != 0 && Win32.IsClipboardFormatAvailable(RegViewerIgnore))
            return true;

        if (IsFlagFormatConcealed(RegCanIncludeHistory))
            return true;

        if (IsFlagFormatConcealed(RegCanUploadCloud))
            return true;

        return false;
    }

    private static bool IsFlagFormatConcealed(uint format)
    {
        if (format == 0 || !Win32.IsClipboardFormatAvailable(format))
            return false;

        var hData = Win32.GetClipboardData(format);
        if (hData == 0) return true;

        var size = (long)Win32.GlobalSize(hData);
        if (size <= 0) return true;

        var ptr = Win32.GlobalLock(hData);
        if (ptr == 0) return true;

        try
        {
            return size >= 4
                ? Marshal.ReadInt32(ptr) == 0
                : Marshal.ReadByte(ptr) == 0;
        }
        finally
        {
            Win32.GlobalUnlock(hData);
        }
    }

    private static nint CreateClipboardOwnerWindow() =>
        Win32.CreateWindowExW(0, "STATIC", "", 0, 0, 0, 0, 0, Win32.HWND_MESSAGE, 0, 0, 0);

    private static bool WriteTransientTextCore(string text)
    {
        var textBytes = Encoding.Unicode.GetBytes(text + "\0");
        var zeroDword = BitConverter.GetBytes(0u);
        var oneDword = BitConverter.GetBytes(1u);

        var entries = new List<(uint Format, nint Handle)>(5);
        nint ownerHwnd = 0;
        try
        {
            var hText = AllocateGlobalBytes(textBytes);
            if (hText == 0) return false;
            entries.Add((Win32.CF_UNICODETEXT, hText));

            // Mark transient so Windows Clipboard History, Cloud Sync, and clipboard managers ignore it.
            static void TryStage(List<(uint Format, nint Handle)> list, uint fmt, byte[] bytes)
            {
                if (fmt == 0) return;
                var h = AllocateGlobalBytes(bytes);
                if (h != 0) list.Add((fmt, h));
            }
            TryStage(entries, RegExcludeMonitor, oneDword);
            TryStage(entries, RegCanIncludeHistory, zeroDword);
            TryStage(entries, RegCanUploadCloud, zeroDword);
            TryStage(entries, RegViewerIgnore, [0]);

            ownerHwnd = CreateClipboardOwnerWindow();
            if (ownerHwnd == 0) return false;

            if (!TryOpenClipboard(ownerHwnd)) return false;
            try
            {
                if (!Win32.EmptyClipboard()) return false;

                if (Win32.SetClipboardData(entries[0].Format, entries[0].Handle) == 0)
                    return false;
                entries[0] = (entries[0].Format, 0); // Ownership transferred to Windows clipboard.

                for (var i = 1; i < entries.Count; i++)
                {
                    if (Win32.SetClipboardData(entries[i].Format, entries[i].Handle) != 0)
                        entries[i] = (entries[i].Format, 0);
                }

                return true;
            }
            finally
            {
                Win32.CloseClipboard();
            }
        }
        finally
        {
            foreach (var (_, h) in entries)
            {
                if (h != 0) Win32.GlobalFree(h);
            }
            if (ownerHwnd != 0) Win32.DestroyWindow(ownerHwnd);
        }
    }

    private static void RestoreIfUnchangedCore(SavedClipboard saved, uint expectedSequence)
    {
        if (Win32.GetClipboardSequenceNumber() != expectedSequence)
            return;

        var staged = new List<(uint Format, nint Handle)>(saved.Formats.Count);
        nint ownerHwnd = 0;
        try
        {
            foreach (var entry in saved.Formats)
            {
                var h = AllocateGlobalBytes(entry.Data);
                if (h == 0) return;
                staged.Add((entry.Format, h));
            }

            ownerHwnd = CreateClipboardOwnerWindow();
            if (ownerHwnd == 0) return;

            if (!TryOpenClipboard(ownerHwnd)) return;
            try
            {
                // Re-check sequence inside clipboard lock to eliminate race window.
                if (Win32.GetClipboardSequenceNumber() != expectedSequence)
                    return;

                if (!Win32.EmptyClipboard()) return;

                for (var i = 0; i < staged.Count; i++)
                {
                    if (Win32.SetClipboardData(staged[i].Format, staged[i].Handle) != 0)
                        staged[i] = (staged[i].Format, 0);
                }
            }
            finally
            {
                Win32.CloseClipboard();
            }
        }
        finally
        {
            foreach (var (_, h) in staged)
            {
                if (h != 0) Win32.GlobalFree(h);
            }
            if (ownerHwnd != 0) Win32.DestroyWindow(ownerHwnd);
        }
    }

    private static nint AllocateGlobalBytes(byte[] data)
    {
        var allocSize = Math.Max(1, data.Length);
        var hMem = Win32.GlobalAlloc(Win32.GMEM_MOVEABLE | Win32.GMEM_ZEROINIT, (nuint)allocSize);
        if (hMem == 0) return 0;

        var ptr = Win32.GlobalLock(hMem);
        if (ptr == 0)
        {
            Win32.GlobalFree(hMem);
            return 0;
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
        return hMem;
    }

    private static bool SetClipboardBytes(uint format, byte[] data)
    {
        var hMem = AllocateGlobalBytes(data);
        if (hMem == 0) return false;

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
