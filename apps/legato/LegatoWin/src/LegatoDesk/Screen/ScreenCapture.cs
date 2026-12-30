using System.Runtime.InteropServices;
using System.Runtime.InteropServices.WindowsRuntime;
using LegatoCore.Model;
using LegatoDesk.Native;
using Windows.Graphics.Imaging;
using Windows.Storage.Streams;

namespace LegatoDesk;

/// <summary>
/// Enumerates active Windows display monitors, captures full physical-pixel BGRA screenshots via GDI,
/// crops sub-regions, and decodes image files/buffers via WinRT <c>BitmapDecoder</c>.
/// </summary>
public static class ScreenCapture
{
    private const uint MaxDecodedDimension = 8192;

    public static IReadOnlyList<MonitorInfo> GetMonitors()
    {
        var monitors = new List<MonitorInfo>();

        Win32.EnumDisplayMonitors(0, 0, (nint hMonitor, nint _, ref Win32.RECT _, nint _) =>
        {
            var info = new Win32.MONITORINFOEXW
            {
                cbSize = (uint)Marshal.SizeOf<Win32.MONITORINFOEXW>()
            };
            if (!Win32.GetMonitorInfoW(hMonitor, ref info))
                return true;

            var dpiScale = GetMonitorDpiScale(hMonitor);
            var bounds = new RectF(
                info.rcMonitor.Left,
                info.rcMonitor.Top,
                info.rcMonitor.Width,
                info.rcMonitor.Height);
            var work = new RectF(
                info.rcWork.Left,
                info.rcWork.Top,
                info.rcWork.Width,
                info.rcWork.Height);
            var isPrimary = (info.dwFlags & Win32.MONITORINFOF_PRIMARY) != 0;

            monitors.Add(new MonitorInfo(hMonitor, info.szDevice ?? "", bounds, work, dpiScale, isPrimary));
            return true;
        }, 0);

        return monitors;
    }

    public static MonitorInfo? MonitorAt(PointF point)
    {
        var pt = new Win32.POINT { X = (int)Math.Round(point.X), Y = (int)Math.Round(point.Y) };
        var handle = Win32.MonitorFromPoint(pt, Win32.MONITOR_DEFAULTTONEAREST);
        var all = GetMonitors();
        return all.FirstOrDefault(m => m.Handle == handle) ?? all.FirstOrDefault();
    }

    public static double GetMonitorDpiScale(nint hMonitor)
    {
        if (hMonitor != 0)
        {
            try
            {
                if (Win32.GetDpiForMonitor(hMonitor, Win32.MDT_EFFECTIVE_DPI, out var dpiX, out _) == 0 && dpiX >= 72)
                    return dpiX / 96.0;
            }
            catch
            {
                // Fall back to system DPI.
            }
        }

        var dc = Win32.GetDC(0);
        if (dc != 0)
        {
            try
            {
                var dpi = Win32.GetDeviceCaps(dc, Win32.LOGPIXELSX);
                if (dpi >= 72) return dpi / 96.0;
            }
            finally
            {
                Win32.ReleaseDC(0, dc);
            }
        }
        return 1.0;
    }

    /// <summary>Returns the current cursor position in DIPs using the monitor's effective DPI scale.</summary>
    public static PointF GetCursorPositionDip()
    {
        if (!Win32.GetCursorPos(out var pt))
            return new PointF(0, 0);

        var hMon = Win32.MonitorFromPoint(pt, Win32.MONITOR_DEFAULTTONEAREST);
        var scale = GetMonitorDpiScale(hMon);
        if (scale <= 0) scale = 1.0;
        return new PointF(pt.X / scale, pt.Y / scale);
    }

    /// <summary>Converts a physical-pixel rectangle to DIPs using the DPI scale of the monitor containing it, and returns that monitor handle.</summary>
    public static (RectF DipRect, nint MonitorHandle) PhysicalRectToDipWithMonitor(double x, double y, double width, double height)
    {
        var rect = new Win32.RECT
        {
            Left = (int)Math.Floor(x),
            Top = (int)Math.Floor(y),
            Right = (int)Math.Ceiling(x + width),
            Bottom = (int)Math.Ceiling(y + height)
        };
        var hMon = Win32.MonitorFromRect(ref rect, Win32.MONITOR_DEFAULTTONEAREST);
        var scale = GetMonitorDpiScale(hMon);
        if (scale <= 0) scale = 1.0;
        return (new RectF(x / scale, y / scale, width / scale, height / scale), hMon);
    }

    /// <summary>Converts a physical-pixel rectangle to DIPs using the DPI scale of the monitor containing it.</summary>
    public static RectF PhysicalRectToDip(double x, double y, double width, double height) =>
        PhysicalRectToDipWithMonitor(x, y, width, height).DipRect;

    public static Task<IReadOnlyList<ScreenCaptureResult>> CaptureAllDisplaysAsync(CancellationToken ct = default) =>
        Task.Run(() =>
        {
            var monitors = GetMonitors();
            var results = new List<ScreenCaptureResult>(monitors.Count);
            foreach (var monitor in monitors)
            {
                ct.ThrowIfCancellationRequested();
                var captured = CaptureMonitor(monitor);
                if (captured is not null)
                    results.Add(captured);
            }
            return (IReadOnlyList<ScreenCaptureResult>)results;
        }, ct);

    public static Task<ScreenCaptureResult?> CaptureDisplayAsync(nint monitorHandle, CancellationToken ct = default) =>
        Task.Run(() =>
        {
            var monitor = GetMonitors().FirstOrDefault(m => m.Handle == monitorHandle);
            return monitor is not null ? CaptureMonitor(monitor) : null;
        }, ct);

    public static ScreenCaptureResult? CaptureMonitor(MonitorInfo monitor)
    {
        var width = (int)Math.Round(monitor.Bounds.Width);
        var height = (int)Math.Round(monitor.Bounds.Height);
        if (width <= 0 || height <= 0) return null;

        var screenDc = Win32.GetDC(0);
        if (screenDc == 0) return null;

        nint memDc = 0;
        nint dib = 0;
        nint oldObj = 0;

        try
        {
            memDc = Win32.CreateCompatibleDC(screenDc);
            if (memDc == 0) return null;

            var bmi = new Win32.BITMAPINFO
            {
                bmiHeader = new Win32.BITMAPINFOHEADER
                {
                    biSize = (uint)Marshal.SizeOf<Win32.BITMAPINFOHEADER>(),
                    biWidth = width,
                    biHeight = -height, // top-down BGRA
                    biPlanes = 1,
                    biBitCount = 32,
                    biCompression = Win32.BI_RGB
                }
            };

            dib = Win32.CreateDIBSection(memDc, ref bmi, Win32.DIB_RGB_COLORS, out var bitsPtr, 0, 0);
            if (dib == 0 || bitsPtr == 0) return null;

            oldObj = Win32.SelectObject(memDc, dib);

            var srcX = (int)Math.Round(monitor.Bounds.X);
            var srcY = (int)Math.Round(monitor.Bounds.Y);
            if (!Win32.BitBlt(memDc, 0, 0, width, height, screenDc, srcX, srcY, Win32.SRCCOPY | Win32.CAPTUREBLT))
                return null;

            var byteCount = checked(width * height * 4);
            var bgra = new byte[byteCount];
            Marshal.Copy(bitsPtr, bgra, 0, byteCount);

            // Force opaque alpha channel (GDI BitBlt leaves alpha byte 0 on some desktop surfaces).
            for (var i = 3; i < bgra.Length; i += 4)
                bgra[i] = 255;

            return new ScreenCaptureResult(bgra, width, height, monitor.Bounds, monitor.DpiScale, monitor.Handle);
        }
        finally
        {
            if (oldObj != 0 && memDc != 0) Win32.SelectObject(memDc, oldObj);
            if (dib != 0) Win32.DeleteObject(dib);
            if (memDc != 0) Win32.DeleteDC(memDc);
            Win32.ReleaseDC(0, screenDc);
        }
    }

    /// <summary>Crops <paramref name="region"/> (in pixel coordinates relative to <paramref name="source"/>) into a new BGRA buffer.</summary>
    public static ScreenCaptureResult Crop(ScreenCaptureResult source, RectF region)
    {
        var x = Math.Clamp((int)Math.Floor(region.X), 0, source.Width);
        var y = Math.Clamp((int)Math.Floor(region.Y), 0, source.Height);
        var right = Math.Clamp((int)Math.Ceiling(region.MaxX), x, source.Width);
        var bottom = Math.Clamp((int)Math.Ceiling(region.MaxY), y, source.Height);

        var cropW = right - x;
        var cropH = bottom - y;
        if (cropW <= 0 || cropH <= 0)
        {
            return new ScreenCaptureResult(
                [], 0, 0,
                new RectF(source.MonitorBounds.X + x, source.MonitorBounds.Y + y, 0, 0),
                source.DpiScale, source.MonitorHandle);
        }

        var cropped = new byte[checked(cropW * cropH * 4)];
        var srcStride = source.Width * 4;
        var dstStride = cropW * 4;

        for (var row = 0; row < cropH; row++)
        {
            var srcOffset = (y + row) * srcStride + x * 4;
            var dstOffset = row * dstStride;
            System.Buffer.BlockCopy(source.BgraPixels, srcOffset, cropped, dstOffset, dstStride);
        }

        return new ScreenCaptureResult(
            cropped,
            cropW,
            cropH,
            new RectF(source.MonitorBounds.X + x, source.MonitorBounds.Y + y, cropW, cropH),
            source.DpiScale,
            source.MonitorHandle);
    }

    public static async Task<ScreenCaptureResult> DecodeImageFileAsync(string filePath, CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(filePath) || !File.Exists(filePath))
            throw new PictureProblemException(PictureProblemKind.NotAPicture, "Image file not found.");

        byte[] bytes;
        try
        {
            bytes = await File.ReadAllBytesAsync(filePath, ct).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch
        {
            throw new PictureProblemException(PictureProblemKind.NotAPicture, "Unable to read image file.");
        }

        return await DecodeEncodedImageAsync(bytes, ct).ConfigureAwait(false);
    }

    public static async Task<ScreenCaptureResult> DecodeEncodedImageAsync(byte[] imageBytes, CancellationToken ct = default)
    {
        if (imageBytes is null || imageBytes.Length == 0)
            throw new PictureProblemException(PictureProblemKind.NotAPicture, "Image data is empty.");

        ct.ThrowIfCancellationRequested();
        try
        {
            using var stream = new InMemoryRandomAccessStream();
            await stream.WriteAsync(imageBytes.AsBuffer());
            stream.Seek(0);

            var decoder = await BitmapDecoder.CreateAsync(stream);
            var origW = decoder.OrientedPixelWidth;
            var origH = decoder.OrientedPixelHeight;
            if (origW == 0 || origH == 0)
                throw new PictureProblemException(PictureProblemKind.NotAPicture);

            var transform = new BitmapTransform();
            var longest = Math.Max(origW, origH);
            if (longest > MaxDecodedDimension)
            {
                var scale = (double)MaxDecodedDimension / longest;
                transform.ScaledWidth = Math.Max(1u, (uint)Math.Round(origW * scale));
                transform.ScaledHeight = Math.Max(1u, (uint)Math.Round(origH * scale));
                transform.InterpolationMode = BitmapInterpolationMode.Cubic;
            }

            var pixelData = await decoder.GetPixelDataAsync(
                BitmapPixelFormat.Bgra8,
                BitmapAlphaMode.Premultiplied,
                transform,
                ExifOrientationMode.RespectExifOrientation,
                ColorManagementMode.DoNotColorManage);

            var bgra = pixelData.DetachPixelData();
            var width = (int)(transform.ScaledWidth > 0 ? transform.ScaledWidth : origW);
            var height = (int)(transform.ScaledHeight > 0 ? transform.ScaledHeight : origH);

            return new ScreenCaptureResult(bgra, width, height, new RectF(0, 0, width, height), 1.0, 0);
        }
        catch (PictureProblemException)
        {
            throw;
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch
        {
            throw new PictureProblemException(PictureProblemKind.NotAPicture, "Unsupported image format.");
        }
    }
}
