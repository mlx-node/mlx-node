using System.Text.Json;
using LegatoCore.Model;

namespace LegatoCore.Store;

/// <summary>
/// Persists <see cref="WritingSettings"/> atomically to <c>%LOCALAPPDATA%\Legato\settings.json</c>
/// with lossy resilient deserialization and cross-process reload support.
/// </summary>
public sealed class SettingsStore
{
    public static JsonSerializerOptions JsonOptions { get; } = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        WriteIndented = false
    };

    private readonly object _lock = new();
    private readonly string? _filePath;
    private WritingSettings _settings;
    private bool _isReading;

    public event Action<WritingSettings>? Changed;

    public WritingSettings Settings
    {
        get { lock (_lock) return _settings; }
        set
        {
            bool changed;
            lock (_lock)
            {
                changed = value != _settings;
                if (changed)
                {
                    _settings = value;
                    if (!_isReading) SaveLocked();
                }
            }
            if (changed) Changed?.Invoke(value);
        }
    }

    /// <summary>Pass null for in-memory settings (previews and tests).</summary>
    public SettingsStore(string? filePath = null)
    {
        _filePath = filePath;
        _settings = ReadFile(filePath) ?? new WritingSettings();
    }

    public static string DefaultDirectory() =>
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Legato");

    public static SettingsStore Shared(string? directory = null)
    {
        var dir = directory ?? DefaultDirectory();
        Directory.CreateDirectory(dir);
        return new SettingsStore(Path.Combine(dir, "settings.json"));
    }

    public static SettingsStore Memory(WritingSettings? initial = null)
    {
        var store = new SettingsStore(filePath: null);
        if (initial is not null) store.Settings = initial;
        return store;
    }

    public void Update(Func<WritingSettings, WritingSettings> mutate)
    {
        WritingSettings next;
        bool changed;
        lock (_lock)
        {
            next = mutate(_settings);
            changed = next != _settings;
            if (changed)
            {
                _settings = next;
                if (!_isReading) SaveLocked();
            }
        }
        if (changed) Changed?.Invoke(next);
    }

    /// <summary>Reads what another process changed without writing it back.</summary>
    public void Reload()
    {
        var fresh = ReadFile(_filePath);
        if (fresh is null) return;

        bool changed;
        lock (_lock)
        {
            if (fresh == _settings) return;
            _isReading = true;
            try
            {
                _settings = fresh;
                changed = true;
            }
            finally
            {
                _isReading = false;
            }
        }
        if (changed) Changed?.Invoke(fresh);
    }

    private static WritingSettings? ReadFile(string? path)
    {
        if (path is null || !File.Exists(path)) return null;
        try
        {
            var bytes = File.ReadAllBytes(path);
            ReadOnlySpan<byte> span = bytes;
            if (span.Length >= 3 && span[0] == 0xEF && span[1] == 0xBB && span[2] == 0xBF)
            {
                span = span[3..];
            }
            return JsonSerializer.Deserialize<WritingSettings>(span, JsonOptions);
        }
        catch
        {
            return null;
        }
    }

    private void SaveLocked()
    {
        if (_filePath is null) return;
        try
        {
            var bytes = JsonSerializer.SerializeToUtf8Bytes(_settings, JsonOptions);
            WriteAtomic(_filePath, bytes);
        }
        catch
        {
            // Ignore transient write failures
        }
    }

    internal static void WriteAtomic(string filePath, byte[] bytes)
    {
        var dir = Path.GetDirectoryName(filePath);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        var tmp = $"{filePath}.tmp.{Environment.ProcessId}.{Guid.NewGuid():N}";
        try
        {
            File.WriteAllBytes(tmp, bytes);
            File.Move(tmp, filePath, overwrite: true);
        }
        finally
        {
            try { if (File.Exists(tmp)) File.Delete(tmp); } catch { }
        }
    }
}
