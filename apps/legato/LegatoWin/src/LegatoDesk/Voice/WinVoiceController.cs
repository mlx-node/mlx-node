using System.Globalization;
using System.Runtime.InteropServices;
using LegatoCore.Model;
using LegatoCore.Text;
using LegatoCore.Voice;
using LegatoDesk.Native;
using Windows.Media;
using Windows.Media.Audio;
using Windows.Media.Core;
using Windows.Media.MediaProperties;
using Windows.Media.Playback;
using Windows.Media.Render;
using Windows.Media.SpeechSynthesis;

namespace LegatoDesk;

internal static class MemoryBufferInterop
{
    private static readonly Guid IidMemoryBufferByteAccess = new("5B0D3235-4DBA-4D44-865E-8F1D0E4FD04D");

    public static unsafe bool TryGetBuffer(Windows.Foundation.IMemoryBufferReference reference, out byte* data, out uint capacity)
    {
        data = null;
        capacity = 0;

        nint unk = 0;
        var mustReleaseUnk = false;
        if (reference is WinRT.IWinRTObject winrtObj)
        {
            unk = winrtObj.NativeObject.ThisPtr;
        }
        else
        {
            unk = Marshal.GetIUnknownForObject(reference);
            mustReleaseUnk = true;
        }

        if (unk == 0) return false;

        nint byteAccess = 0;
        try
        {
            var iid = IidMemoryBufferByteAccess;
            var hr = Marshal.QueryInterface(unk, in iid, out byteAccess);
            if (hr != 0 || byteAccess == 0) return false;

            // IMemoryBufferByteAccess::GetBuffer is vtable slot 3 (after IUnknown QI/AddRef/Release).
            var vtbl = *(nint**)byteAccess;
            var getBuffer = (delegate* unmanaged[Stdcall]<nint, byte**, uint*, int>)vtbl[3];
            byte* ptr = null;
            uint cap = 0;
            hr = getBuffer(byteAccess, &ptr, &cap);
            if (hr != 0 || ptr == null) return false;

            data = ptr;
            capacity = cap;
            return true;
        }
        finally
        {
            if (byteAccess != 0) Marshal.Release(byteAccess);
            if (mustReleaseUnk && unk != 0) Marshal.Release(unk);
        }
    }
}

/// <summary>
/// Controls text-to-speech playback on Windows using either Windows <c>SpeechSynthesizer</c> + <c>MediaPlayer</c>
/// (with word-boundary highlight tracking via <c>TimedMetadataTracks</c>) or Gemini <see cref="NaturalVoice"/>
/// streaming 24kHz PCM16 through WinRT <c>AudioGraph</c> (with <c>winmm</c> <c>waveOut</c> fallback).
/// </summary>
public sealed class WinVoiceController : IVoiceController
{
    private readonly Func<VoiceSettings> _getSettings;
    private readonly NaturalVoice? _naturalVoice;
    private readonly object _lock = new();

    private CancellationTokenSource? _activeCts;
    private IDisposable? _activePlayer;
    private long _turn;
    private bool _disposed;

    public VoiceState State { get; private set; } = VoiceState.Idle;
    public string? SpeakingId { get; private set; }
    public TextRange? CurrentWord { get; private set; }
    public VoiceProblem? LastError { get; private set; }

    public event Action<VoiceEvent>? Changed;

    public WinVoiceController(Func<VoiceSettings> getSettings, NaturalVoice? naturalVoice = null)
    {
        _getSettings = getSettings;
        _naturalVoice = naturalVoice;
    }

    public void Speak(string text, string? language, string utteranceId, VoiceSource? sourceOverride = null)
    {
        bool isSame;
        lock (_lock)
        {
            if (_disposed) return;
            isSame = SpeakingId == utteranceId;
        }

        Stop();
        if (isSame || string.IsNullOrWhiteSpace(text))
            return;

        var settings = _getSettings();
        var effectiveSource = sourceOverride ?? settings.Source;
        var resolvedLang = language ?? Languages.Detect(text) ?? CultureInfo.CurrentUICulture.Name;
        if (string.IsNullOrWhiteSpace(resolvedLang)) resolvedLang = "en-US";

        CancellationTokenSource cts;
        long mine;
        lock (_lock)
        {
            mine = Interlocked.Increment(ref _turn);
            cts = new CancellationTokenSource();
            _activeCts = cts;
            SpeakingId = utteranceId;
            State = VoiceState.Loading;
            CurrentWord = null;
            LastError = null;
        }

        Emit(new VoiceEvent(VoiceState.Loading, utteranceId));

        if (effectiveSource == VoiceSource.Gemini && _naturalVoice is not null)
        {
            _ = RunNaturalSpeechAsync(text, utteranceId, settings, mine, cts.Token);
        }
        else
        {
            _ = RunSystemSpeechAsync(text, resolvedLang, utteranceId, settings, mine, cts.Token);
        }
    }

    public void Stop()
    {
        CancellationTokenSource? cts;
        IDisposable? player;
        bool hadState;

        lock (_lock)
        {
            Interlocked.Increment(ref _turn);
            cts = _activeCts;
            _activeCts = null;
            player = _activePlayer;
            _activePlayer = null;

            hadState = State != VoiceState.Idle || SpeakingId is not null || CurrentWord is not null;
            State = VoiceState.Idle;
            SpeakingId = null;
            CurrentWord = null;
            LastError = null;
        }

        if (cts is not null)
        {
            try { cts.Cancel(); } catch { }
            cts.Dispose();
        }
        if (player is not null)
        {
            try { player.Dispose(); } catch { }
        }

        if (hadState)
            Emit(new VoiceEvent(VoiceState.Idle));
    }

    // -----------------------------------------------------------------------
    // System Voices Enumeration & Selection (with zh-Hant -> zh-TW/zh-HK fix)
    // -----------------------------------------------------------------------

    public Task<IReadOnlyList<SystemVoiceInfo>> GetSystemVoicesAsync(CancellationToken cancellationToken = default) =>
        Task.Run(() => (IReadOnlyList<SystemVoiceInfo>)ReadInstalledVoices(), cancellationToken);

    public Task<IReadOnlyDictionary<string, SystemVoiceChoice>> GetVoiceChoicesAsync(
        IEnumerable<string> languageTags,
        CancellationToken cancellationToken = default) =>
        Task.Run(() =>
        {
            var all = ReadInstalledVoices();
            var deviceLangs = Languages.DeviceLanguages;
            var map = new Dictionary<string, SystemVoiceChoice>(StringComparer.OrdinalIgnoreCase);

            foreach (var tag in languageTags)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var sorted = SortVoicesForLanguage(all, tag, deviceLangs);
                var standard = PickVoice(tag, pickedId: null, all, deviceLangs);
                map[tag] = new SystemVoiceChoice(sorted, standard);
            }
            return (IReadOnlyDictionary<string, SystemVoiceChoice>)map;
        }, cancellationToken);

    private static List<SystemVoiceInfo> ReadInstalledVoices()
    {
        try
        {
            return SpeechSynthesizer.AllVoices
                .Select(v => new SystemVoiceInfo(
                    Id: v.Id,
                    Name: v.DisplayName,
                    LanguageTag: v.Language,
                    IsNeural: IsNeuralVoice(v)))
                .ToList();
        }
        catch
        {
            return [];
        }
    }

    private static bool IsNeuralVoice(VoiceInformation voice) =>
        voice.DisplayName.Contains("Natural", StringComparison.OrdinalIgnoreCase)
        || voice.DisplayName.Contains("Neural", StringComparison.OrdinalIgnoreCase)
        || voice.Id.Contains("Natural", StringComparison.OrdinalIgnoreCase)
        || voice.Id.Contains("Neural", StringComparison.OrdinalIgnoreCase);

    internal static List<SystemVoiceInfo> SortVoicesForLanguage(
        IReadOnlyList<SystemVoiceInfo> all,
        string languageTag,
        IReadOnlyList<string> deviceLanguages)
    {
        var key = Languages.Base(languageTag);
        var preferredRegion = deviceLanguages
            .FirstOrDefault(d => Languages.Base(d) == key) is { } own
            ? ExtractRegion(own)
            : null;

        return all
            .Where(v => Languages.Base(v.LanguageTag) == key)
            .OrderByDescending(v => v.IsNeural)
            .ThenByDescending(v => preferredRegion is not null && string.Equals(ExtractRegion(v.LanguageTag), preferredRegion, StringComparison.OrdinalIgnoreCase))
            .ThenBy(v => v.LanguageTag, StringComparer.OrdinalIgnoreCase)
            .ThenBy(v => v.Name, StringComparer.CurrentCultureIgnoreCase)
            .ThenBy(v => v.Id, StringComparer.Ordinal)
            .ToList();
    }

    internal static SystemVoiceInfo? PickVoice(
        string languageTag,
        string? pickedId,
        IReadOnlyList<SystemVoiceInfo> all,
        IReadOnlyList<string> deviceLanguages)
    {
        if (!string.IsNullOrEmpty(pickedId))
        {
            var exact = all.FirstOrDefault(v => string.Equals(v.Id, pickedId, StringComparison.Ordinal));
            if (exact is not null) return exact;
        }

        var key = Languages.Base(languageTag);
        var candidates = PreferredTags(languageTag, key, deviceLanguages);

        foreach (var tag in candidates)
        {
            var match = all
                .Where(v => string.Equals(v.LanguageTag, tag, StringComparison.OrdinalIgnoreCase)
                    && Languages.Base(v.LanguageTag) == key)
                .OrderByDescending(v => v.IsNeural)
                .ThenBy(v => v.Name, StringComparer.CurrentCultureIgnoreCase)
                .FirstOrDefault();
            if (match is not null) return match;
        }

        return SortVoicesForLanguage(all, languageTag, deviceLanguages).FirstOrDefault();
    }

    private static List<string> PreferredTags(string languageTag, string key, IReadOnlyList<string> deviceLanguages)
    {
        var own = deviceLanguages.Where(d => Languages.Base(d) == key).ToList();
        if (key == "zh-Hant")
        {
            var isCantonese = languageTag.StartsWith("yue", StringComparison.OrdinalIgnoreCase);
            var region = ExtractRegion(languageTag) ?? own.Select(ExtractRegion).FirstOrDefault(r => r is not null);
            var isHongKong = isCantonese || string.Equals(region, "HK", StringComparison.OrdinalIgnoreCase)
                || string.Equals(region, "MO", StringComparison.OrdinalIgnoreCase);
            return isHongKong ? ["zh-HK", "zh-TW"] : ["zh-TW", "zh-HK"];
        }
        if (key == "zh-Hans")
            return ["zh-CN", "zh-SG"];

        var list = new List<string>();
        if (ExtractRegion(languageTag) is null)
        {
            list.AddRange(own);
            list.Add(languageTag);
        }
        else
        {
            list.Add(languageTag);
            list.AddRange(own);
        }
        list.Add(key);
        return list;
    }

    private static string? ExtractRegion(string tag)
    {
        var parts = tag.Replace('_', '-').Split('-', StringSplitOptions.RemoveEmptyEntries);
        for (var i = 1; i < parts.Length; i++)
        {
            if (parts[i].Length == 2 && parts[i].All(char.IsAsciiLetter))
                return parts[i].ToUpperInvariant();
        }
        return null;
    }

    private static double SpeakingRateFor(VoiceSpeed speed) => speed switch
    {
        VoiceSpeed.Slow => 0.8,
        VoiceSpeed.Normal => 1.0,
        VoiceSpeed.Fast => 1.25,
        VoiceSpeed.Faster => 1.55,
        _ => 1.0
    };

    // -----------------------------------------------------------------------
    // SystemSpeaker (Windows SpeechSynthesizer + MediaPlayer + Word Boundaries)
    // -----------------------------------------------------------------------

    private async Task RunSystemSpeechAsync(
        string text,
        string languageTag,
        string utteranceId,
        VoiceSettings settings,
        long mine,
        CancellationToken ct)
    {
        SpeechSynthesizer? synth = null;
        try
        {
            var allVoices = ReadInstalledVoices();
            var langKey = Languages.Base(languageTag);
            settings.SystemVoices.TryGetValue(langKey, out var pickedId);
            var chosen = PickVoice(languageTag, pickedId, allVoices, Languages.DeviceLanguages);

            if (chosen is null)
            {
                Finish(mine, VoiceProblem.NoVoice(languageTag));
                return;
            }

            var winVoice = SpeechSynthesizer.AllVoices.FirstOrDefault(v => v.Id == chosen.Id);
            if (winVoice is null)
            {
                Finish(mine, VoiceProblem.NoVoice(languageTag));
                return;
            }

            synth = new SpeechSynthesizer
            {
                Voice = winVoice
            };
            synth.Options.IncludeWordBoundaryMetadata = true;
            synth.Options.SpeakingRate = SpeakingRateFor(settings.Speed);

            var stream = await synth.SynthesizeTextToStreamAsync(text);
            if (ct.IsCancellationRequested || Interlocked.Read(ref _turn) != mine)
            {
                stream.Dispose();
                return;
            }

            var handle = new SystemPlaybackSession(
                stream,
                text.Length,
                onStarted: () => MarkSpeaking(mine, utteranceId, word: null),
                onWord: range => MarkSpeaking(mine, utteranceId, range),
                onEnded: () => Finish(mine, problem: null),
                onFailed: msg => Finish(mine, VoiceProblem.Model(WritingProblem.Other(msg))));

            if (!RegisterPlayer(mine, handle))
            {
                handle.Dispose();
                return;
            }

            handle.Play();
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception ex)
        {
            Finish(mine, VoiceProblem.Model(WritingProblem.Other(ex.Message)));
        }
        finally
        {
            synth?.Dispose();
        }
    }

    private sealed class SystemPlaybackSession : IDisposable
    {
        private readonly SpeechSynthesisStream _stream;
        private readonly MediaSource _source;
        private readonly MediaPlaybackItem _item;
        private readonly MediaPlayer _player;
        private readonly int _textLength;
        private readonly Action _onStarted;
        private readonly Action<TextRange> _onWord;
        private readonly Action _onEnded;
        private readonly Action<string> _onFailed;
        private bool _disposed;

        public SystemPlaybackSession(
            SpeechSynthesisStream stream,
            int textLength,
            Action onStarted,
            Action<TextRange> onWord,
            Action onEnded,
            Action<string> onFailed)
        {
            _stream = stream;
            _textLength = textLength;
            _onStarted = onStarted;
            _onWord = onWord;
            _onEnded = onEnded;
            _onFailed = onFailed;

            _source = MediaSource.CreateFromStream(stream, stream.ContentType);
            _item = new MediaPlaybackItem(_source);
            _item.TimedMetadataTracksChanged += OnTimedMetadataTracksChanged;

            _player = new MediaPlayer
            {
                AutoPlay = false,
                Source = _item
            };
            _player.MediaOpened += OnMediaOpened;
            _player.MediaEnded += OnMediaEnded;
            _player.MediaFailed += OnMediaFailed;
            AttachMetadataTracks();
        }

        public void Play()
        {
            if (!_disposed)
                _player.Play();
        }

        private void OnMediaOpened(MediaPlayer sender, object args)
        {
            if (_disposed) return;
            AttachMetadataTracks();
            _onStarted();
        }

        private void OnTimedMetadataTracksChanged(MediaPlaybackItem sender, Windows.Foundation.Collections.IVectorChangedEventArgs args)
        {
            if (!_disposed)
                AttachMetadataTracks();
        }

        private void AttachMetadataTracks()
        {
            var tracks = _item.TimedMetadataTracks;
            for (var i = 0; i < tracks.Count; i++)
            {
                var track = tracks[i];
                if (track.TimedMetadataKind == TimedMetadataKind.Speech)
                {
                    tracks.SetPresentationMode((uint)i, TimedMetadataTrackPresentationMode.ApplicationPresented);
                    track.CueEntered -= OnCueEntered;
                    track.CueEntered += OnCueEntered;
                }
            }
        }

        private void OnCueEntered(TimedMetadataTrack sender, MediaCueEventArgs args)
        {
            if (_disposed || args.Cue is not SpeechCue cue) return;
            if (!cue.StartPositionInInput.HasValue || !cue.EndPositionInInput.HasValue) return;

            var start = Math.Clamp(cue.StartPositionInInput.Value, 0, _textLength);
            var end = Math.Clamp(cue.EndPositionInInput.Value, start, _textLength);
            if (end > start)
                _onWord(new TextRange(start, end - start));
        }

        private void OnMediaEnded(MediaPlayer sender, object args)
        {
            if (!_disposed) _onEnded();
        }

        private void OnMediaFailed(MediaPlayer sender, MediaPlayerFailedEventArgs args)
        {
            if (!_disposed) _onFailed(args.ErrorMessage ?? "Audio playback failed.");
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            try
            {
                _player.Pause();
                _player.Source = null;
                _player.MediaOpened -= OnMediaOpened;
                _player.MediaEnded -= OnMediaEnded;
                _player.MediaFailed -= OnMediaFailed;
                _item.TimedMetadataTracksChanged -= OnTimedMetadataTracksChanged;
                foreach (var track in _item.TimedMetadataTracks)
                    track.CueEntered -= OnCueEntered;
            }
            catch { }

            try { _player.Dispose(); } catch { }
            try { _source.Dispose(); } catch { }
            try { _stream.Dispose(); } catch { }
        }
    }

    // -----------------------------------------------------------------------
    // NaturalSpeaker (Gemini 24kHz PCM16 -> AudioGraph + waveOut fallback)
    // -----------------------------------------------------------------------

    private async Task RunNaturalSpeechAsync(
        string text,
        string utteranceId,
        VoiceSettings settings,
        long mine,
        CancellationToken ct)
    {
        if (_naturalVoice is null)
        {
            Finish(mine, VoiceProblem.Model(WritingProblem.NotSetUp()));
            return;
        }

        const int sampleRate = NaturalVoice.SampleRate;
        const int prebufferSamples = sampleRate / 4; // 250ms pre-buffer
        var speed = SpeakingRateFor(settings.Speed);

        IPcmStreamPlayer? player = null;
        try
        {
            var buffered = new List<short>(prebufferSamples * 2);
            var started = false;
            var totalSamples = 0;
            byte? halfByte = null;

            await foreach (var chunk in _naturalVoice.SpeechAsync(text, settings.GeminiVoice, ct).ConfigureAwait(false))
            {
                if (ct.IsCancellationRequested || Interlocked.Read(ref _turn) != mine)
                    return;

                var samples = DecodePcm16(chunk, ref halfByte);
                if (samples.Length == 0) continue;

                if (player is null)
                {
                    player = await CreatePcmPlayerAsync(sampleRate, speed).ConfigureAwait(false);
                    if (!RegisterPlayer(mine, player))
                    {
                        player.Dispose();
                        return;
                    }
                }

                totalSamples += samples.Length;
                if (!started)
                {
                    buffered.AddRange(samples);
                    if (buffered.Count >= prebufferSamples)
                    {
                        player.Enqueue(buffered.ToArray());
                        buffered.Clear();
                        player.Play();
                        started = true;
                        MarkSpeaking(mine, utteranceId, word: null);
                    }
                }
                else
                {
                    player.Enqueue(samples);
                }
            }

            if (ct.IsCancellationRequested || Interlocked.Read(ref _turn) != mine)
                return;

            if (totalSamples == 0 || player is null)
            {
                Finish(mine, VoiceProblem.Model(WritingProblem.BadAnswer()));
                return;
            }

            if (!started && buffered.Count > 0)
            {
                player.Enqueue(buffered.ToArray());
                buffered.Clear();
                player.Play();
                MarkSpeaking(mine, utteranceId, word: null);
            }

            await player.DrainAsync(ct).ConfigureAwait(false);
            if (!ct.IsCancellationRequested && Interlocked.Read(ref _turn) == mine)
                Finish(mine, problem: null);
        }
        catch (OperationCanceledException)
        {
        }
        catch (WritingProblemException ex)
        {
            Finish(mine, VoiceProblem.Model(ex.Problem));
        }
        catch (Exception ex)
        {
            Finish(mine, VoiceProblem.Model(WritingProblem.FromException(ex)));
        }
    }

    private static short[] DecodePcm16(byte[] chunk, ref byte? halfByte)
    {
        var totalBytes = chunk.Length + (halfByte.HasValue ? 1 : 0);
        var sampleCount = totalBytes / 2;
        if (sampleCount == 0)
        {
            if (chunk.Length == 1) halfByte = chunk[0];
            return [];
        }

        var samples = new short[sampleCount];
        var srcIdx = 0;
        var outIdx = 0;

        if (halfByte.HasValue)
        {
            samples[outIdx++] = (short)(halfByte.Value | (chunk[0] << 8));
            srcIdx = 1;
            halfByte = null;
        }

        while (srcIdx + 1 < chunk.Length)
        {
            samples[outIdx++] = (short)(chunk[srcIdx] | (chunk[srcIdx + 1] << 8));
            srcIdx += 2;
        }

        if (srcIdx < chunk.Length)
            halfByte = chunk[srcIdx];

        return samples;
    }

    private static async Task<IPcmStreamPlayer> CreatePcmPlayerAsync(int sampleRate, double speed)
    {
        try
        {
            var graphPlayer = await AudioGraphPcmPlayer.TryCreateAsync(sampleRate, speed).ConfigureAwait(false);
            if (graphPlayer is not null)
                return graphPlayer;
        }
        catch
        {
            // Fall through to winmm waveOut fallback.
        }

        return new WaveOutPcmPlayer(sampleRate, speed);
    }

    private interface IPcmStreamPlayer : IDisposable
    {
        void Enqueue(short[] pcm16Samples);
        void Play();
        Task DrainAsync(CancellationToken ct);
    }

    /// <summary>Primary PCM16 streaming player using WinRT <c>AudioGraph</c> + <c>AudioFrameInputNode</c>.</summary>
    private sealed class AudioGraphPcmPlayer : IPcmStreamPlayer
    {
        private readonly AudioGraph _graph;
        private readonly AudioDeviceOutputNode _outputNode;
        private readonly AudioFrameInputNode _inputNode;
        private readonly object _drainLock = new();
        private readonly TaskCompletionSource<bool> _drained = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private int _pendingFrames;
        private bool _streamComplete;
        private bool _disposed;

        private AudioGraphPcmPlayer(AudioGraph graph, AudioDeviceOutputNode outputNode, AudioFrameInputNode inputNode)
        {
            _graph = graph;
            _outputNode = outputNode;
            _inputNode = inputNode;
            _inputNode.AudioFrameCompleted += OnFrameCompleted;
        }

        public static async Task<AudioGraphPcmPlayer?> TryCreateAsync(int sampleRate, double speed)
        {
            var settings = new AudioGraphSettings(AudioRenderCategory.Speech);
            var created = await AudioGraph.CreateAsync(settings);
            if (created.Status != AudioGraphCreationStatus.Success || created.Graph is null)
                return null;

            var graph = created.Graph;
            var outputResult = await graph.CreateDeviceOutputNodeAsync();
            if (outputResult.Status != AudioDeviceNodeCreationStatus.Success || outputResult.DeviceOutputNode is null)
            {
                graph.Dispose();
                return null;
            }

            var encoding = AudioEncodingProperties.CreatePcm((uint)sampleRate, channelCount: 1, bitsPerSample: 32);
            encoding.Subtype = MediaEncodingSubtypes.Float;

            var inputNode = graph.CreateFrameInputNode(encoding);
            inputNode.PlaybackSpeedFactor = Math.Clamp(speed, 0.5, 2.0);
            inputNode.AddOutgoingConnection(outputResult.DeviceOutputNode);
            inputNode.Stop();

            return new AudioGraphPcmPlayer(graph, outputResult.DeviceOutputNode, inputNode);
        }

        public unsafe void Enqueue(short[] pcm16Samples)
        {
            if (pcm16Samples.Length == 0) return;

            lock (_drainLock)
            {
                if (_disposed) return;
            }

            var frame = new AudioFrame((uint)(pcm16Samples.Length * sizeof(float)));
            using (var buffer = frame.LockBuffer(AudioBufferAccessMode.Write))
            using (var reference = buffer.CreateReference())
            {
                if (!MemoryBufferInterop.TryGetBuffer(reference, out var dataPtr, out var capacity))
                    return;
                var floats = (float*)dataPtr;
                var maxFloats = (int)(capacity / sizeof(float));
                var count = Math.Min(pcm16Samples.Length, maxFloats);
                for (var i = 0; i < count; i++)
                    floats[i] = pcm16Samples[i] / 32768f;
            }

            lock (_drainLock)
            {
                if (_disposed) return;
                _pendingFrames++;
            }

            try
            {
                _inputNode.AddFrame(frame);
            }
            catch
            {
                bool shouldComplete;
                lock (_drainLock)
                {
                    _pendingFrames--;
                    shouldComplete = _streamComplete && _pendingFrames <= 0;
                }
                if (shouldComplete)
                    _drained.TrySetResult(true);
                throw;
            }
        }

        public void Play()
        {
            lock (_drainLock)
            {
                if (_disposed) return;
            }
            _graph.Start();
            _inputNode.Start();
        }

        public async Task DrainAsync(CancellationToken ct)
        {
            bool alreadyDrained;
            lock (_drainLock)
            {
                _streamComplete = true;
                alreadyDrained = _disposed || _pendingFrames <= 0;
            }

            if (alreadyDrained)
            {
                _drained.TrySetResult(true);
                return;
            }

            using var reg = ct.Register(() => _drained.TrySetCanceled(ct));
            await _drained.Task.ConfigureAwait(false);
        }

        private void OnFrameCompleted(AudioFrameInputNode sender, AudioFrameCompletedEventArgs args)
        {
            bool shouldComplete;
            lock (_drainLock)
            {
                _pendingFrames--;
                shouldComplete = _streamComplete && _pendingFrames <= 0;
            }

            if (shouldComplete)
                _drained.TrySetResult(true);
        }

        public void Dispose()
        {
            lock (_drainLock)
            {
                if (_disposed) return;
                _disposed = true;
            }
            _drained.TrySetResult(false);
            try { _inputNode.AudioFrameCompleted -= OnFrameCompleted; } catch { }
            try { _inputNode.Stop(); } catch { }
            try { _graph.Stop(); } catch { }
            try { _inputNode.Dispose(); } catch { }
            try { _outputNode.Dispose(); } catch { }
            try { _graph.Dispose(); } catch { }
        }
    }

    /// <summary>Fallback PCM16 streaming player via <c>winmm.dll</c> <c>waveOut</c> with double-buffered headers.</summary>
    private sealed class WaveOutPcmPlayer : IPcmStreamPlayer
    {
        private sealed class SubmittedBuffer
        {
            public required GCHandle DataPin { get; init; }
            public required nint HeaderPtr { get; init; }
        }

        private readonly object _lock = new();
        private readonly Dictionary<nint, SubmittedBuffer> _inFlight = new();
        private readonly Queue<short[]> _pendingBeforePlay = new();
        private readonly Win32.WaveOutProc _callbackDelegate;
        private readonly TaskCompletionSource<bool> _drained = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private readonly double _speed;

        private nint _hWaveOut;
        private int _activeUnprepares;
        private bool _playing;
        private bool _streamComplete;
        private bool _disposed;

        public WaveOutPcmPlayer(int sampleRate, double speed)
        {
            _speed = Math.Clamp(speed, 0.5, 2.0);
            _callbackDelegate = OnWaveOutMessage;

            var fmt = new Win32.WAVEFORMATEX
            {
                wFormatTag = Win32.WAVE_FORMAT_PCM,
                nChannels = 1,
                nSamplesPerSec = (uint)sampleRate,
                wBitsPerSample = 16,
                nBlockAlign = 2,
                nAvgBytesPerSec = (uint)(sampleRate * 2),
                cbSize = 0
            };

            var res = Win32.waveOutOpen(out _hWaveOut, Win32.WAVE_MAPPER, ref fmt, _callbackDelegate, 0, Win32.CALLBACK_FUNCTION);
            if (res != 0 || _hWaveOut == 0)
                throw WritingProblem.Other($"Unable to open Windows audio output (error {res}).").ToException();
        }

        public void Enqueue(short[] pcm16Samples)
        {
            if (pcm16Samples.Length == 0) return;
            var scaled = Math.Abs(_speed - 1.0) > 0.01 ? ResampleLinear(pcm16Samples, _speed) : pcm16Samples;

            lock (_lock)
            {
                if (_disposed) return;
                if (!_playing)
                    _pendingBeforePlay.Enqueue(scaled);
                else
                    SubmitLocked(scaled);
            }
        }

        public void Play()
        {
            lock (_lock)
            {
                if (_disposed || _playing) return;
                _playing = true;
                while (_pendingBeforePlay.Count > 0)
                    SubmitLocked(_pendingBeforePlay.Dequeue());
            }
        }

        public async Task DrainAsync(CancellationToken ct)
        {
            bool alreadyDrained;
            lock (_lock)
            {
                _streamComplete = true;
                alreadyDrained = _disposed || (_inFlight.Count == 0 && _activeUnprepares == 0);
            }

            if (alreadyDrained)
            {
                _drained.TrySetResult(true);
                return;
            }

            using var reg = ct.Register(() => _drained.TrySetCanceled(ct));
            await _drained.Task.ConfigureAwait(false);
        }

        private void SubmitLocked(short[] samples)
        {
            if (_disposed || _hWaveOut == 0 || samples.Length == 0) return;

            var bytes = new byte[samples.Length * 2];
            Buffer.BlockCopy(samples, 0, bytes, 0, bytes.Length);
            var pin = GCHandle.Alloc(bytes, GCHandleType.Pinned);
            var hdrSize = Marshal.SizeOf<Win32.WAVEHDR>();
            var hdrPtr = Marshal.AllocHGlobal(hdrSize);

            var hdr = new Win32.WAVEHDR
            {
                lpData = pin.AddrOfPinnedObject(),
                dwBufferLength = (uint)bytes.Length,
                dwFlags = 0
            };
            Marshal.StructureToPtr(hdr, hdrPtr, fDeleteOld: false);

            if (Win32.waveOutPrepareHeader(_hWaveOut, hdrPtr, (uint)hdrSize) != 0)
            {
                Marshal.FreeHGlobal(hdrPtr);
                pin.Free();
                return;
            }

            _inFlight[hdrPtr] = new SubmittedBuffer { DataPin = pin, HeaderPtr = hdrPtr };
            if (Win32.waveOutWrite(_hWaveOut, hdrPtr, (uint)hdrSize) != 0)
            {
                _inFlight.Remove(hdrPtr);
                Win32.waveOutUnprepareHeader(_hWaveOut, hdrPtr, (uint)hdrSize);
                Marshal.FreeHGlobal(hdrPtr);
                pin.Free();
            }
        }

        private void OnWaveOutMessage(nint hwo, uint uMsg, nuint dwInstance, nuint dwParam1, nuint dwParam2)
        {
            if (uMsg != Win32.WOM_DONE) return;
            var hdrPtr = (nint)dwParam1;
            // Free off the winmm audio callback thread to avoid waveOut deadlocks.
            Task.Run(() => ReleaseCompletedBuffer(hdrPtr));
        }

        private void ReleaseCompletedBuffer(nint hdrPtr)
        {
            SubmittedBuffer? buf = null;
            nint hwo = 0;

            lock (_lock)
            {
                if (_inFlight.Remove(hdrPtr, out buf))
                {
                    hwo = _hWaveOut;
                    _activeUnprepares++;
                }
            }

            if (buf is null)
                return;

            var canFree = hwo == 0;
            try
            {
                if (hwo != 0)
                {
                    try
                    {
                        var rc = Win32.waveOutUnprepareHeader(hwo, buf.HeaderPtr, (uint)Marshal.SizeOf<Win32.WAVEHDR>());
                        canFree = rc == 0;
                    }
                    catch
                    {
                        canFree = false;
                    }
                }
            }
            finally
            {
                if (canFree)
                {
                    Marshal.FreeHGlobal(buf.HeaderPtr);
                    if (buf.DataPin.IsAllocated) buf.DataPin.Free();
                }
                else
                {
                    // Driver still claims ownership (e.g. WAVERR_STILLPLAYING): keep pinned rather than freeing live DMA memory.
                    RetainOwnedBuffer(buf);
                }

                bool done;
                lock (_lock)
                {
                    _activeUnprepares--;
                    done = _streamComplete && _inFlight.Count == 0 && _activeUnprepares == 0;
                    if (_activeUnprepares == 0)
                        Monitor.PulseAll(_lock);
                }

                if (done)
                    _drained.TrySetResult(true);
            }
        }

        private static readonly object RetainedLock = new();
        private static readonly List<object> RetainedNativeRoots = [];

        private static void RetainOwnedBuffer(SubmittedBuffer buf)
        {
            lock (RetainedLock) RetainedNativeRoots.Add(buf);
        }

        private static void RetainActiveDelegate(Win32.WaveOutProc callback)
        {
            lock (RetainedLock) RetainedNativeRoots.Add(callback);
        }

        private static short[] ResampleLinear(short[] input, double speed)
        {
            var outLen = Math.Max(1, (int)Math.Round(input.Length / speed));
            var output = new short[outLen];
            for (var i = 0; i < outLen; i++)
            {
                var pos = i * speed;
                var idx = (int)pos;
                var frac = pos - idx;
                if (idx >= input.Length - 1)
                {
                    output[i] = input[^1];
                }
                else
                {
                    var sample = input[idx] * (1.0 - frac) + input[idx + 1] * frac;
                    output[i] = (short)Math.Clamp((int)Math.Round(sample), short.MinValue, short.MaxValue);
                }
            }
            return output;
        }

        public void Dispose()
        {
            nint hwo;

            lock (_lock)
            {
                if (_disposed) return;
                _disposed = true;
                hwo = _hWaveOut;
                _pendingBeforePlay.Clear();
            }

            _drained.TrySetResult(false);

            if (hwo != 0)
            {
                // Call waveOutReset outside _lock so synchronous WOM_DONE callbacks from winmm never deadlock.
                try { Win32.waveOutReset(hwo); } catch { }

                List<SubmittedBuffer> remaining;
                lock (_lock)
                {
                    remaining = _inFlight.Values.ToList();
                    _inFlight.Clear();
                }

                var hdrSize = (uint)Marshal.SizeOf<Win32.WAVEHDR>();
                foreach (var buf in remaining)
                {
                    var unprepOk = false;
                    try
                    {
                        unprepOk = Win32.waveOutUnprepareHeader(hwo, buf.HeaderPtr, hdrSize) == 0;
                    }
                    catch
                    {
                        unprepOk = false;
                    }

                    if (unprepOk)
                    {
                        Marshal.FreeHGlobal(buf.HeaderPtr);
                        if (buf.DataPin.IsAllocated) buf.DataPin.Free();
                    }
                    else
                    {
                        RetainOwnedBuffer(buf);
                    }
                }

                // Wait until all concurrent ReleaseCompletedBuffer calls finish waveOutUnprepareHeader
                // before closing the waveOut device handle.
                lock (_lock)
                {
                    while (_activeUnprepares > 0)
                        Monitor.Wait(_lock);
                    _hWaveOut = 0;
                }

                var closedOk = false;
                try { closedOk = Win32.waveOutClose(hwo) == 0; } catch { closedOk = false; }
                if (!closedOk)
                {
                    // Device handle refused close while callbacks may still fire: keep delegate rooted.
                    RetainActiveDelegate(_callbackDelegate);
                }
            }

            // Keep native callback delegate alive until AFTER waveOutClose finishes.
            GC.KeepAlive(_callbackDelegate);
        }
    }

    // -----------------------------------------------------------------------
    // State Transition Helpers
    // -----------------------------------------------------------------------

    private bool RegisterPlayer(long mine, IDisposable player)
    {
        lock (_lock)
        {
            if (_disposed || Interlocked.Read(ref _turn) != mine)
                return false;
            _activePlayer = player;
            return true;
        }
    }

    private void MarkSpeaking(long mine, string utteranceId, TextRange? word)
    {
        lock (_lock)
        {
            if (_disposed || Interlocked.Read(ref _turn) != mine)
                return;
            State = VoiceState.Speaking;
            CurrentWord = word;
        }
        Emit(new VoiceEvent(VoiceState.Speaking, utteranceId, word));
    }

    private void Finish(long mine, VoiceProblem? problem)
    {
        CancellationTokenSource? cts;
        IDisposable? player;
        string? utteranceId;

        lock (_lock)
        {
            if (_disposed || Interlocked.Read(ref _turn) != mine)
                return;

            Interlocked.Increment(ref _turn);
            utteranceId = SpeakingId;
            cts = _activeCts;
            _activeCts = null;
            player = _activePlayer;
            _activePlayer = null;

            State = VoiceState.Idle;
            SpeakingId = null;
            CurrentWord = null;
            LastError = problem;
        }

        if (cts is not null)
        {
            try { cts.Cancel(); } catch { }
            cts.Dispose();
        }
        if (player is not null)
        {
            try { player.Dispose(); } catch { }
        }

        Emit(new VoiceEvent(VoiceState.Idle, utteranceId, null, problem));
    }

    private void Emit(VoiceEvent ev)
    {
        try { Changed?.Invoke(ev); }
        catch { }
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed) return;
            _disposed = true;
        }
        Stop();
    }
}
