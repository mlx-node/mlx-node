using System.Buffers.Binary;
using System.Globalization;
using System.Net;
using System.Net.Security;
using System.Net.Sockets;
using System.Net.WebSockets;
using System.Runtime.CompilerServices;
using System.Security.Authentication;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Channels;
using LegatoCore.Model;
using LegatoCore.Providers;

namespace LegatoCore.Remote;

/// <summary>
/// Post-quantum host identity verification, ML-DSA-65 cert binding, short-code, and HMAC-SHA256 PIN proof
/// matching <c>packages/desktop/src/remote/pq-tls.ts</c> and <c>HostProof.swift</c>.
/// </summary>
public static class HostProof
{
    public const string PqGroup = "X25519MLKEM768";
    private const string BindingPrefix = "portato-pq-tls-binding-v1";
    private const string PairingPinProofPrefix = "portato-pair-v1";

    /// <summary>Uppercase 64-char hex without colons or spaces, or null if not a valid SHA-256 hex fingerprint.</summary>
    public static string? NormalizeFingerprint(string? text)
    {
        if (string.IsNullOrEmpty(text)) return null;
        var sb = new StringBuilder(64);
        foreach (var c in text)
        {
            if (c == ':' || char.IsWhiteSpace(c)) continue;
            sb.Append(char.ToUpperInvariant(c));
        }
        var hex = sb.ToString();
        return IsHex(hex, 64) ? hex : null;
    }

    public static bool FingerprintsEqual(string? a, string? b)
    {
        var na = NormalizeFingerprint(a);
        var nb = NormalizeFingerprint(b);
        if (na is null || nb is null || na.Length != nb.Length) return false;
        return CryptographicOperations.FixedTimeEquals(Encoding.ASCII.GetBytes(na), Encoding.ASCII.GetBytes(nb));
    }

    public static string FingerprintOfCertificate(byte[] der) =>
        Convert.ToHexString(SHA256.HashData(der));

    public static byte[]? DerFromPublicKeyPem(string pem)
    {
        var lines = pem.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries)
            .Select(l => l.Trim())
            .ToList();
        if (lines.Count < 3 || lines[0] != "-----BEGIN PUBLIC KEY-----" || lines[^1] != "-----END PUBLIC KEY-----")
            return null;
        try
        {
            return Convert.FromBase64String(string.Concat(lines.Skip(1).Take(lines.Count - 2)));
        }
        catch
        {
            return null;
        }
    }

    public static string DeriveHostId(byte[] spkiDer) =>
        Convert.ToHexStringLower(SHA256.HashData(spkiDer))[..32];

    public static bool IsHostId(string? text) =>
        text is not null && IsHex(text, 32) && text == text.ToLowerInvariant();

    public static byte[] CertBindingMessage(string hostId, string fingerprint) =>
        Encoding.UTF8.GetBytes($"{BindingPrefix}|{hostId}|{NormalizeFingerprint(fingerprint) ?? fingerprint}");

    /// <summary>Verifies ML-DSA-65 cert binding signature AND confirms hostId == DeriveHostId(identityPubKeyPem).</summary>
    public static bool VerifyCertBinding(string hostId, string certFingerprint256, string identityPubKeyPem, string signatureBase64Url)
    {
        try
        {
            if (string.IsNullOrEmpty(hostId) || string.IsNullOrEmpty(signatureBase64Url)) return false;
            var normFp = NormalizeFingerprint(certFingerprint256);
            if (normFp is null) return false;
            var spkiDer = DerFromPublicKeyPem(identityPubKeyPem);
            if (spkiDer is null) return false;

            var expectedHostId = DeriveHostId(spkiDer);
            if (!CryptographicOperations.FixedTimeEquals(
                Encoding.UTF8.GetBytes(hostId),
                Encoding.UTF8.GetBytes(expectedHostId)))
                return false;

            if (!TryDecodeBase64Url(signatureBase64Url, out var sigBytes)) return false;
#pragma warning disable SYSLIB5006
            if (!MLDsa.IsSupported) return false;

            using var mldsa = MLDsa.ImportSubjectPublicKeyInfo(spkiDer);
            if (mldsa.Algorithm != MLDsaAlgorithm.MLDsa65) return false;

            var message = Encoding.UTF8.GetBytes($"{BindingPrefix}|{hostId}|{normFp}");
            return mldsa.VerifyData(message, sigBytes);
#pragma warning restore SYSLIB5006
        }
        catch
        {
            return false;
        }
    }

    /// <summary><c>XXXX-XXXX</c> verification code bound to hostId and cert fingerprint.</summary>
    public static string FormatShortCode(string hostId, string fingerprint)
    {
        var normFp = NormalizeFingerprint(fingerprint) ?? fingerprint.ToUpperInvariant();
        var digest = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes($"{hostId}|{normFp}")));
        return $"{digest[..4]}-{digest.Substring(4, 4)}";
    }

    /// <summary>Normalizes user-entered short code to <c>XXXX-XXXX</c>, or null if malformed.</summary>
    public static string? NormalizeShortCode(string? typed)
    {
        if (string.IsNullOrWhiteSpace(typed)) return null;
        var s = typed.Trim().ToUpperInvariant();
        if (s.Length == 9 && s[4] == '-') s = s[..4] + s[5..];
        return IsHex(s, 8) ? $"{s[..4]}-{s[4..]}" : null;
    }

    public static string? NormalizePin(string? typed)
    {
        if (string.IsNullOrWhiteSpace(typed)) return null;
        var digits = new string(typed.Where(c => !char.IsWhiteSpace(c)).ToArray());
        return digits.Length == 6 && digits.All(char.IsAsciiDigit) ? digits : null;
    }

    /// <summary><c>HMAC-SHA256(pin, "portato-pair-v1|&lt;hostId&gt;|&lt;normFp&gt;")</c> base64url.</summary>
    public static string ComputePinProof(string pin, string hostId, string certFingerprint256)
    {
        var normFp = NormalizeFingerprint(certFingerprint256) ?? certFingerprint256.ToUpperInvariant();
        var key = Encoding.UTF8.GetBytes(pin.Trim());
        var msg = Encoding.UTF8.GetBytes($"{PairingPinProofPrefix}|{hostId}|{normFp}");
        return EncodeBase64Url(HMACSHA256.HashData(key, msg));
    }

    public static string RandomHex(int byteCount) =>
        Convert.ToHexStringLower(RandomNumberGenerator.GetBytes(byteCount));

    public static bool IsHex(string text, int expectedLength)
    {
        if (text.Length != expectedLength) return false;
        foreach (var c in text)
        {
            var ok = c is (>= '0' and <= '9') or (>= 'A' and <= 'F') or (>= 'a' and <= 'f');
            if (!ok) return false;
        }
        return true;
    }

    public static string EncodeBase64Url(byte[] bytes) =>
        Convert.ToBase64String(bytes).TrimEnd('=').Replace('+', '-').Replace('/', '_');

    public static bool TryDecodeBase64Url(string input, out byte[] bytes)
    {
        bytes = [];
        if (string.IsNullOrEmpty(input)) return false;
        foreach (var c in input)
        {
            if (!(char.IsAsciiLetterOrDigit(c) || c is '-' or '_')) return false;
        }
        var padded = input.Replace('-', '+').Replace('_', '/');
        var mod = padded.Length % 4;
        if (mod == 1) return false;
        if (mod > 0) padded += new string('=', 4 - mod);
        try
        {
            bytes = Convert.FromBase64String(padded);
            return true;
        }
        catch
        {
            return false;
        }
    }
}

/// <summary>Cloudflare relay URL &amp; key validation matching <c>packages/desktop/src/remote/relay/address.ts</c>.</summary>
public static class RelayAddress
{
    public static string? NormalizeOrigin(string? text, bool allowLocalHttp = false)
    {
        if (string.IsNullOrEmpty(text) || Encoding.UTF8.GetByteCount(text) > 512) return null;
        if (text.Any(c => char.IsWhiteSpace(c) || !char.IsAscii(c))) return null;
        if (!Uri.TryCreate(text, UriKind.Absolute, out var uri)) return null;
        if (!string.IsNullOrEmpty(uri.UserInfo) || !string.IsNullOrEmpty(uri.Query) || !string.IsNullOrEmpty(uri.Fragment))
            return null;
        if (uri.AbsolutePath is not ("" or "/")) return null;

        var host = uri.Host.ToLowerInvariant();
        if (uri.Scheme.Equals("https", StringComparison.OrdinalIgnoreCase))
            return uri.Port == 443 && IsWorkerHost(host) ? $"https://{host}" : null;

        if (allowLocalHttp && uri.Scheme.Equals("http", StringComparison.OrdinalIgnoreCase) && host is "127.0.0.1" or "localhost")
            return uri.Port > 0 ? $"http://{host}:{uri.Port}" : null;

        return null;
    }

    public static bool IsKey(string? text)
    {
        if (text is null || text.Length != 43) return false;
        foreach (var c in text)
        {
            if (!(char.IsAsciiLetterOrDigit(c) || c is '-' or '_')) return false;
        }
        return true;
    }

    public static RelayConfig? TryParseRoute(JsonElement element, bool allowLocalHttp = false)
    {
        if (element.ValueKind != JsonValueKind.Object) return null;
        if (!element.TryGetProperty("url", out var urlProp) || urlProp.ValueKind != JsonValueKind.String) return null;
        if (!element.TryGetProperty("accessKey", out var keyProp) || keyProp.ValueKind != JsonValueKind.String) return null;
        var origin = NormalizeOrigin(urlProp.GetString(), allowLocalHttp);
        var key = keyProp.GetString();
        return origin is not null && IsKey(key) ? new RelayConfig(origin, key!) : null;
    }

    public static RelayConfig? TryParseRoute(JsonNode? node, bool allowLocalHttp = false)
    {
        if (node is not JsonObject obj) return null;
        var origin = NormalizeOrigin(obj["url"]?.GetValue<string>(), allowLocalHttp);
        var key = obj["accessKey"]?.GetValue<string>();
        return origin is not null && IsKey(key) ? new RelayConfig(origin, key!) : null;
    }

    private static bool IsWorkerHost(string host)
    {
        var labels = host.Split('.');
        return labels.Length == 4 && labels[2] == "workers" && labels[3] == "dev"
            && IsLabel(labels[0]) && IsLabel(labels[1]);
    }

    private static bool IsLabel(string label) =>
        label.Length is >= 1 and <= 63
        && label[0] != '-' && label[^1] != '-'
        && label.All(c => c is (>= '0' and <= '9') or (>= 'a' and <= 'z') or '-');
}

/// <summary>Client-leg Cloudflare Relay binary frame codec: <c>[len u32 BE][type u8][stream u32 BE][payload]</c>.</summary>
public enum RelayFrameType : byte
{
    Open = 1,
    Data = 2,
    Window = 3,
    Fin = 4,
    Reset = 5
}

public readonly record struct RelayFrame(RelayFrameType Type, uint StreamId, byte[] Payload)
{
    public const int HeaderBytes = 9;
    public const int InitialWindowBytes = 256 * 1024;
    public const int MaxDataPayloadBytes = 64 * 1024;
    public const int MaxResetReasonBytes = 256;
    public const int MaxMessageBytes = 1024 * 1024;
    public const int MaxFramesPerMessage = 256;
    public const int CloseHostOffline = 4004;

    public const string ProtocolHeader = "x-portato-relay-protocol";
    public const string ProtocolVersion = "1";
    public const string AccessKeyHeader = "x-portato-relay-key";
    public const string ConnectPath = "/v1/connect";

    public static RelayFrame Open(uint streamId) => new(RelayFrameType.Open, streamId, []);
    public static RelayFrame Data(uint streamId, byte[] payload) => new(RelayFrameType.Data, streamId, payload);
    public static RelayFrame Fin(uint streamId) => new(RelayFrameType.Fin, streamId, []);

    public static RelayFrame Window(uint streamId, int credit)
    {
        var payload = new byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(payload, (uint)Math.Max(0, credit));
        return new(RelayFrameType.Window, streamId, payload);
    }

    public static RelayFrame Reset(uint streamId, string reason)
    {
        var utf8 = Encoding.UTF8.GetBytes(reason);
        if (utf8.Length > MaxResetReasonBytes)
        {
            var end = MaxResetReasonBytes;
            while (end > 0 && (utf8[end] & 0xC0) == 0x80) end--;
            utf8 = utf8[..end];
        }
        return new(RelayFrameType.Reset, streamId, utf8);
    }

    public byte[] Encode()
    {
        var buf = new byte[HeaderBytes + Payload.Length];
        BinaryPrimitives.WriteUInt32BigEndian(buf.AsSpan(0, 4), (uint)(5 + Payload.Length));
        buf[4] = (byte)Type;
        BinaryPrimitives.WriteUInt32BigEndian(buf.AsSpan(5, 4), StreamId);
        if (Payload.Length > 0) Payload.CopyTo(buf.AsSpan(HeaderBytes));
        return buf;
    }

    public static List<RelayFrame> DecodeAll(ReadOnlySpan<byte> message)
    {
        if (message.IsEmpty || message.Length > MaxMessageBytes)
            throw new InvalidDataException("Invalid relay message size.");

        var frames = new List<RelayFrame>();
        var offset = 0;
        while (offset < message.Length)
        {
            if (frames.Count >= MaxFramesPerMessage || message.Length - offset < HeaderBytes)
                throw new InvalidDataException("Truncated or oversized relay frame sequence.");

            var length = BinaryPrimitives.ReadUInt32BigEndian(message.Slice(offset, 4));
            if (length < 5 || length - 5 > MaxDataPayloadBytes || message.Length - offset - 4 < (int)length)
                throw new InvalidDataException("Invalid relay frame length.");

            var rawType = message[offset + 4];
            if (rawType is < 1 or > 5)
                throw new InvalidDataException($"Unknown relay frame type {rawType}.");
            var type = (RelayFrameType)rawType;
            var streamId = BinaryPrimitives.ReadUInt32BigEndian(message.Slice(offset + 5, 4));
            if (streamId == 0)
                throw new InvalidDataException("Relay stream ID must be non-zero.");

            var payloadLen = (int)(length - 5);
            var validLen = type switch
            {
                RelayFrameType.Open or RelayFrameType.Fin => payloadLen == 0,
                RelayFrameType.Data => payloadLen <= MaxDataPayloadBytes,
                RelayFrameType.Window => payloadLen == 4,
                RelayFrameType.Reset => payloadLen <= MaxResetReasonBytes,
                _ => false
            };
            if (!validLen)
                throw new InvalidDataException($"Relay frame {type} payload length {payloadLen} invalid.");

            var payload = payloadLen > 0 ? message.Slice(offset + HeaderBytes, payloadLen).ToArray() : [];
            frames.Add(new RelayFrame(type, streamId, payload));
            offset += 4 + (int)length;
        }
        return frames;
    }
}

/// <summary>Bidirectional Stream backed by a single multiplexed stream over a Cloudflare Relay WebSocket.</summary>
public sealed class RelayMuxStream : Stream
{
    private const long MaxSendWindow = 16 * 1024 * 1024;
    private readonly ClientWebSocket _ws;
    private readonly uint _streamId;
    private readonly Channel<byte[]> _incoming = Channel.CreateUnbounded<byte[]>(new UnboundedChannelOptions { SingleReader = true });
    private readonly SemaphoreSlim _sendLock = new(1, 1);
    private readonly CancellationTokenSource _cts = new();
    private readonly CancellationTokenSource _closedCts = new();
    private readonly Task _readLoop;
    private byte[]? _currentChunk;
    private int _currentOffset;
    private int _uncredited;
    private long _sendWindow = RelayFrame.InitialWindowBytes;
    private readonly SemaphoreSlim _windowSignal = new(0, 1);
    private int _disposed;

    private RelayMuxStream(ClientWebSocket ws, uint streamId)
    {
        _ws = ws;
        _streamId = streamId;
        _readLoop = Task.Run(() => ReceiveLoopAsync(_cts.Token));
    }

    public static async Task<RelayMuxStream> ConnectAsync(RelayConfig relay, CancellationToken cancellationToken)
    {
        var wsUri = relay.Url.StartsWith("https://", StringComparison.OrdinalIgnoreCase)
            ? "wss://" + relay.Url["https://".Length..] + RelayFrame.ConnectPath
            : "ws://" + relay.Url["http://".Length..] + RelayFrame.ConnectPath;

        var ws = new ClientWebSocket();
        ws.Options.SetRequestHeader(RelayFrame.ProtocolHeader, RelayFrame.ProtocolVersion);
        ws.Options.SetRequestHeader(RelayFrame.AccessKeyHeader, relay.AccessKey);

        try
        {
            await ws.ConnectAsync(new Uri(wsUri), cancellationToken);
            var openFrame = RelayFrame.Open(1).Encode();
            await ws.SendAsync(openFrame, WebSocketMessageType.Binary, endOfMessage: true, cancellationToken);
            return new RelayMuxStream(ws, 1);
        }
        catch
        {
            ws.Dispose();
            throw;
        }
    }

    public bool HostOffline { get; private set; }

    public override bool CanRead => true;
    public override bool CanSeek => false;
    public override bool CanWrite => true;
    public override long Length => throw new NotSupportedException();
    public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }

    public override void Flush() { }
    public override Task FlushAsync(CancellationToken cancellationToken) => Task.CompletedTask;
    public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
    public override void SetLength(long value) => throw new NotSupportedException();
    public override int Read(byte[] buffer, int offset, int count) => ReadAsync(buffer.AsMemory(offset, count)).AsTask().GetAwaiter().GetResult();
    public override void Write(byte[] buffer, int offset, int count) => WriteAsync(buffer.AsMemory(offset, count)).AsTask().GetAwaiter().GetResult();

    public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
    {
        while (_currentChunk is null || _currentOffset >= _currentChunk.Length)
        {
            if (!await _incoming.Reader.WaitToReadAsync(cancellationToken))
                return 0;
            if (!_incoming.Reader.TryRead(out _currentChunk))
                return 0;
            _currentOffset = 0;
        }

        var available = _currentChunk.Length - _currentOffset;
        var toCopy = Math.Min(available, buffer.Length);
        _currentChunk.AsSpan(_currentOffset, toCopy).CopyTo(buffer.Span);
        _currentOffset += toCopy;

        _uncredited += toCopy;
        if (_uncredited >= RelayFrame.InitialWindowBytes / 2)
        {
            var credit = _uncredited;
            _uncredited = 0;
            _ = SendWindowUpdateAsync(credit);
        }
        return toCopy;
    }

    public override async ValueTask WriteAsync(ReadOnlyMemory<byte> buffer, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        var offset = 0;
        while (offset < buffer.Length)
        {
            while (Volatile.Read(ref _sendWindow) <= 0)
            {
                if (_closedCts.IsCancellationRequested || Volatile.Read(ref _disposed) != 0)
                    throw new IOException("Relay stream is closed.");

                CancellationTokenSource linked;
                try
                {
                    linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, _closedCts.Token);
                }
                catch (ObjectDisposedException)
                {
                    throw new IOException("Relay stream is closed.");
                }

                using (linked)
                {
                    try
                    {
                        await _windowSignal.WaitAsync(linked.Token);
                    }
                    catch (OperationCanceledException) when (_closedCts.IsCancellationRequested && !cancellationToken.IsCancellationRequested)
                    {
                        throw new IOException("Relay stream is closed.");
                    }
                    catch (ObjectDisposedException)
                    {
                        throw new IOException("Relay stream is closed.");
                    }
                }
            }

            int chunkLen;
            while (true)
            {
                var avail = Volatile.Read(ref _sendWindow);
                if (avail <= 0)
                {
                    chunkLen = 0;
                    break;
                }
                var want = (int)Math.Min(Math.Min(buffer.Length - offset, RelayFrame.MaxDataPayloadBytes), avail);
                if (Interlocked.CompareExchange(ref _sendWindow, avail - want, avail) == avail)
                {
                    chunkLen = want;
                    break;
                }
            }
            if (chunkLen == 0) continue;

            var chunk = buffer.Slice(offset, chunkLen).ToArray();
            await SendFrameAsync(RelayFrame.Data(_streamId, chunk), cancellationToken);
            offset += chunkLen;
        }
    }

    private async Task SendWindowUpdateAsync(int credit)
    {
        try
        {
            await SendFrameAsync(RelayFrame.Window(_streamId, credit), CancellationToken.None);
        }
        catch
        {
            // Best-effort window credit on closing/disposed stream.
        }
    }

    private async Task SendFrameAsync(RelayFrame frame, CancellationToken cancellationToken)
    {
        if (Volatile.Read(ref _disposed) != 0)
        {
            if (frame.Type == RelayFrameType.Data)
                throw new IOException("Relay stream is closed.");
            return;
        }

        var acquired = false;
        try
        {
            await _sendLock.WaitAsync(cancellationToken);
            acquired = true;
            if (Volatile.Read(ref _disposed) != 0 || _ws.State != WebSocketState.Open)
            {
                if (frame.Type == RelayFrameType.Data)
                    throw new IOException("Relay stream is closed.");
                return;
            }
            await _ws.SendAsync(frame.Encode(), WebSocketMessageType.Binary, endOfMessage: true, cancellationToken);
        }
        catch (ObjectDisposedException)
        {
            if (frame.Type == RelayFrameType.Data)
                throw new IOException("Relay stream is closed.");
        }
        finally
        {
            if (acquired)
            {
                try { _sendLock.Release(); } catch (ObjectDisposedException) { }
            }
        }
    }

    private async Task ReceiveLoopAsync(CancellationToken token)
    {
        var buf = new byte[64 * 1024];
        using var msg = new MemoryStream();
        try
        {
            while (!token.IsCancellationRequested && _ws.State == WebSocketState.Open)
            {
                msg.SetLength(0);
                ValueWebSocketReceiveResult result;
                do
                {
                    result = await _ws.ReceiveAsync(buf.AsMemory(), token);
                    if (result.MessageType == WebSocketMessageType.Close)
                    {
                        if ((int?)_ws.CloseStatus == RelayFrame.CloseHostOffline) HostOffline = true;
                        _incoming.Writer.TryComplete();
                        return;
                    }
                    msg.Write(buf, 0, result.Count);
                    if (msg.Length > RelayFrame.MaxMessageBytes)
                        throw new InvalidDataException("Relay message too large.");
                } while (!result.EndOfMessage);

                if (result.MessageType != WebSocketMessageType.Binary || msg.Length == 0) continue;

                foreach (var frame in RelayFrame.DecodeAll(msg.GetBuffer().AsSpan(0, (int)msg.Length)))
                {
                    if (frame.StreamId != _streamId) continue;
                    switch (frame.Type)
                    {
                        case RelayFrameType.Data:
                            if (frame.Payload.Length > 0)
                                _incoming.Writer.TryWrite(frame.Payload);
                            break;
                        case RelayFrameType.Window:
                            var credit = BinaryPrimitives.ReadUInt32BigEndian(frame.Payload);
                            if (credit == 0) break;
                            while (true)
                            {
                                var current = Volatile.Read(ref _sendWindow);
                                var next = Math.Min(MaxSendWindow, current + credit);
                                if (Interlocked.CompareExchange(ref _sendWindow, next, current) == current)
                                    break;
                            }
                            try { _windowSignal.Release(); }
                            catch (SemaphoreFullException) { }
                            catch (ObjectDisposedException) { }
                            break;
                        case RelayFrameType.Fin:
                            _incoming.Writer.TryComplete();
                            return;
                        case RelayFrameType.Reset:
                            _incoming.Writer.TryComplete(new IOException(Encoding.UTF8.GetString(frame.Payload)));
                            return;
                    }
                }
            }
            _incoming.Writer.TryComplete();
        }
        catch (Exception ex)
        {
            _incoming.Writer.TryComplete(ex);
        }
        finally
        {
            try { _closedCts.Cancel(); } catch (ObjectDisposedException) { }
        }
    }

    protected override void Dispose(bool disposing)
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        if (disposing)
        {
            try { _cts.Cancel(); } catch { }
            try { _closedCts.Cancel(); } catch { }
            try { _ws.Dispose(); } catch { }
            _ = _readLoop.ContinueWith(
                static (_, state) =>
                {
                    var self = (RelayMuxStream)state!;
                    try { self._cts.Dispose(); } catch { }
                    try { self._closedCts.Dispose(); } catch { }
                },
                this,
                CancellationToken.None,
                TaskContinuationOptions.ExecuteSynchronously,
                TaskScheduler.Default);
        }
        base.Dispose(disposing);
    }
}

/// <summary>Raw HTTP/1.1 response over a pinned TLS 1.3 connection.</summary>
public sealed record PinnedHttpResponse(
    int Status,
    IReadOnlyDictionary<string, string> Headers,
    byte[] Body,
    string LeafFingerprint,
    string? ConnectedAddress,
    int? ConnectedPort)
{
    public bool IsOk => Status is >= 200 and < 300;
    public JsonNode? Json
    {
        get
        {
            try { return Body.Length > 0 ? JsonNode.Parse(Body) : null; }
            catch { return null; }
        }
    }
}

public enum HostEngineErrorKind
{
    Link,
    Engine,
    Timeout,
    Cut
}

public sealed class HostEngineException : Exception
{
    public HostEngineErrorKind Kind { get; }
    public LinkProblem? LinkProblem { get; }
    public EngineOffReason? EngineOff { get; }

    private HostEngineException(HostEngineErrorKind kind, LinkProblem? link = null, EngineOffReason? engine = null, string? msg = null)
        : base(msg ?? kind.ToString())
    {
        Kind = kind;
        LinkProblem = link;
        EngineOff = engine;
    }

    public static HostEngineException Link(LinkProblem problem) => new(HostEngineErrorKind.Link, link: problem);
    public static HostEngineException Engine(EngineOffReason reason) => new(HostEngineErrorKind.Engine, engine: reason);
    public static HostEngineException Timeout() => new(HostEngineErrorKind.Timeout);
    public static HostEngineException Cut() => new(HostEngineErrorKind.Cut);
}

/// <summary>
/// TLS 1.3 transport with pinned ECDSA P-256 leaf cert SHA-256 verification, over direct TCP or Cloudflare Relay WebSocket mux.
/// </summary>
public static class PinnedTlsTransport
{
    public sealed record TlsConnection(
        SslStream Ssl,
        IDisposable Underlying,
        string LeafFingerprint,
        string HostHeader,
        string? ConnectedAddress,
        int? ConnectedPort,
        LinkPath Path) : IDisposable
    {
        public void Dispose()
        {
            try { Ssl.Dispose(); } catch { }
            try { Underlying.Dispose(); } catch { }
        }
    }

    public static async Task<TlsConnection> ConnectDirectAsync(
        string host,
        int port,
        string? expectedFingerprint,
        TimeSpan timeout,
        CancellationToken cancellationToken)
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        cts.CancelAfter(timeout);

        var tcp = new TcpClient();
        try
        {
            await tcp.ConnectAsync(host, port, cts.Token);
            tcp.NoDelay = true;
            var (ssl, leaf) = await HandshakeTls13Async(tcp.GetStream(), host, expectedFingerprint, cts.Token);
            var hostHeader = FormatHostHeader(host, port);
            var remoteIp = (tcp.Client.RemoteEndPoint as IPEndPoint)?.Address.ToString() ?? host;
            return new TlsConnection(ssl, tcp, leaf, hostHeader, remoteIp, port, LinkPath.Direct);
        }
        catch
        {
            tcp.Dispose();
            throw;
        }
    }

    public static async Task<TlsConnection> ConnectRelayAsync(
        RelayConfig relay,
        string? expectedFingerprint,
        TimeSpan timeout,
        CancellationToken cancellationToken)
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        cts.CancelAfter(timeout);

        var mux = await RelayMuxStream.ConnectAsync(relay, cts.Token);
        try
        {
            var (ssl, leaf) = await HandshakeTls13Async(mux, "portato.local", expectedFingerprint, cts.Token);
            return new TlsConnection(ssl, mux, leaf, "portato.local", null, null, LinkPath.Relay);
        }
        catch
        {
            mux.Dispose();
            throw;
        }
    }

    private static async Task<(SslStream Ssl, string LeafFingerprint)> HandshakeTls13Async(
        Stream inner,
        string targetHost,
        string? expectedFingerprint,
        CancellationToken cancellationToken)
    {
        string? observedLeaf = null;
        var certMismatch = false;

        var ssl = new SslStream(inner, leaveInnerStreamOpen: false, (_, cert, _, _) =>
        {
            if (cert is null) return false;
            var raw = cert.GetRawCertData();
            observedLeaf = HostProof.FingerprintOfCertificate(raw);
            if (expectedFingerprint is not null)
            {
                if (!HostProof.FingerprintsEqual(observedLeaf, expectedFingerprint))
                {
                    certMismatch = true;
                    return false;
                }
            }
            return true;
        });

        try
        {
            var sni = IPAddress.TryParse(targetHost, out _) ? "portato.local" : targetHost;
            var authOptions = new SslClientAuthenticationOptions
            {
                TargetHost = sni,
                EnabledSslProtocols = SslProtocols.Tls13,
                CertificateRevocationCheckMode = X509RevocationMode.NoCheck
            };
            await ssl.AuthenticateAsClientAsync(authOptions, cancellationToken);
            if (ssl.SslProtocol != SslProtocols.Tls13 || string.IsNullOrEmpty(observedLeaf))
                throw HostEngineException.Link(LinkProblem.IdentityChanged);
            return (ssl, observedLeaf);
        }
        catch
        {
            ssl.Dispose();
            if (certMismatch) throw HostEngineException.Link(LinkProblem.IdentityChanged);
            throw;
        }
    }

    public static async Task<PinnedHttpResponse> SendSingleAsync(
        TlsConnection conn,
        string method,
        string path,
        IReadOnlyList<(string Name, string Value)>? headers,
        JsonNode? body,
        int maxBodyBytes,
        TimeSpan limit,
        CancellationToken cancellationToken)
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        cts.CancelAfter(limit);

        await WriteHttpRequestAsync(conn.Ssl, method, path, conn.HostHeader, headers, body, keepAlive: false, cts.Token);
        var (status, respHeaders, streamBody) = await ReadHttpHeadAndStreamAsync(conn, method, cts.Token, cts.Token);

        using var ms = new MemoryStream();
        await foreach (var piece in streamBody.WithCancellation(cts.Token))
        {
            ms.Write(piece, 0, piece.Length);
            if (ms.Length > maxBodyBytes)
                throw HostEngineException.Cut();
        }
        return new PinnedHttpResponse(status, respHeaders, ms.ToArray(), conn.LeafFingerprint, conn.ConnectedAddress, conn.ConnectedPort);
    }

    internal static async Task WriteHttpRequestAsync(
        SslStream ssl,
        string method,
        string path,
        string hostHeader,
        IReadOnlyList<(string Name, string Value)>? headers,
        JsonNode? body,
        bool keepAlive,
        CancellationToken cancellationToken)
    {
        var bodyBytes = body is not null ? Asking.SerializeSortedUtf8(body) : null;
        var sb = new StringBuilder();
        sb.Append($"{method} {path} HTTP/1.1\r\n");
        sb.Append($"Host: {hostHeader}\r\n");
        sb.Append(keepAlive ? "Connection: keep-alive\r\n" : "Connection: close\r\n");
        if (headers is not null)
        {
            foreach (var (name, value) in headers)
                sb.Append($"{name}: {value}\r\n");
        }
        if (bodyBytes is not null)
        {
            sb.Append("Content-Type: application/json\r\n");
            sb.Append($"Content-Length: {bodyBytes.Length}\r\n");
        }
        else if (method is "POST" or "PUT")
        {
            sb.Append("Content-Length: 0\r\n");
        }
        sb.Append("\r\n");

        var headBytes = Encoding.ASCII.GetBytes(sb.ToString());
        await ssl.WriteAsync(headBytes, cancellationToken);
        if (bodyBytes is not null && bodyBytes.Length > 0)
            await ssl.WriteAsync(bodyBytes, cancellationToken);
        await ssl.FlushAsync(cancellationToken);
    }

    internal static async Task<(int Status, Dictionary<string, string> Headers, IAsyncEnumerable<byte[]> Body)>
        ReadHttpHeadAndStreamAsync(
            TlsConnection conn,
            string requestMethod,
            CancellationToken headerCancellationToken,
            CancellationToken bodyCancellationToken = default)
    {
        var headerBuf = new List<byte>(1024);
        var temp = new byte[4096];
        var headerEnd = -1;

        while (headerEnd < 0)
        {
            var read = await conn.Ssl.ReadAsync(temp, headerCancellationToken);
            if (read == 0) throw HostEngineException.Cut();
            for (var i = 0; i < read; i++) headerBuf.Add(temp[i]);
            headerEnd = FindHeaderEnd(headerBuf);
            if (headerBuf.Count > 64 * 1024) throw HostEngineException.Cut();
        }

        var headStr = Encoding.ASCII.GetString(headerBuf.GetRange(0, headerEnd).ToArray());
        var lines = headStr.Split("\r\n");
        if (lines.Length == 0) throw HostEngineException.Cut();
        var statusParts = lines[0].Split(' ', 3);
        if (statusParts.Length < 2 || !int.TryParse(statusParts[1], out var status))
            throw HostEngineException.Cut();

        var headers = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        for (var i = 1; i < lines.Length; i++)
        {
            var colon = lines[i].IndexOf(':');
            if (colon <= 0) continue;
            var k = lines[i][..colon].Trim().ToLowerInvariant();
            var v = lines[i][(colon + 1)..].Trim();
            headers[k] = headers.TryGetValue(k, out var existing) ? $"{existing}, {v}" : v;
        }

        var bodyStart = headerEnd + 4;
        var leftover = bodyStart < headerBuf.Count
            ? headerBuf.GetRange(bodyStart, headerBuf.Count - bodyStart).ToArray()
            : [];

        var bodyStream = ReadHttpBodyAsync(conn, requestMethod, status, headers, leftover, bodyCancellationToken);
        return (status, headers, bodyStream);
    }

    private static async IAsyncEnumerable<byte[]> ReadHttpBodyAsync(
        TlsConnection conn,
        string requestMethod,
        int status,
        Dictionary<string, string> headers,
        byte[] leftover,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        using var ownedConn = conn;
        if (requestMethod.Equals("HEAD", StringComparison.OrdinalIgnoreCase) || status is 204 or 304)
            yield break;

        var isChunked = headers.TryGetValue("transfer-encoding", out var te)
            && te.Contains("chunked", StringComparison.OrdinalIgnoreCase);

        if (isChunked)
        {
            var reader = new BufferedStreamReader(ownedConn.Ssl, leftover);
            while (true)
            {
                var sizeLine = await reader.ReadLineAsync(cancellationToken) ?? throw HostEngineException.Cut();
                var semi = sizeLine.IndexOf(';');
                if (semi >= 0) sizeLine = sizeLine[..semi];
                if (!int.TryParse(sizeLine.Trim(), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var chunkSize) || chunkSize < 0)
                    throw HostEngineException.Cut();
                if (chunkSize == 0)
                {
                    // Drain trailer lines up to empty line
                    while (true)
                    {
                        var trailer = await reader.ReadLineAsync(cancellationToken);
                        if (string.IsNullOrEmpty(trailer)) break;
                    }
                    yield break;
                }

                var remaining = chunkSize;
                while (remaining > 0)
                {
                    var piece = await reader.ReadUpToAsync(Math.Min(remaining, 16 * 1024), cancellationToken);
                    if (piece.Length == 0) throw HostEngineException.Cut();
                    remaining -= piece.Length;
                    yield return piece;
                }
                // Trailing CRLF after chunk data
                await reader.ReadExactAsync(2, cancellationToken);
            }
        }
        else if (headers.TryGetValue("content-length", out var clText) && long.TryParse(clText, out var contentLength))
        {
            long remaining = contentLength;
            if (leftover.Length > 0 && remaining > 0)
            {
                var take = (int)Math.Min(leftover.Length, remaining);
                remaining -= take;
                yield return take == leftover.Length ? leftover : leftover[..take];
            }
            var buf = new byte[16 * 1024];
            while (remaining > 0)
            {
                var toRead = (int)Math.Min(buf.Length, remaining);
                var read = await ownedConn.Ssl.ReadAsync(buf.AsMemory(0, toRead), cancellationToken);
                if (read == 0) throw HostEngineException.Cut();
                remaining -= read;
                var piece = new byte[read];
                Buffer.BlockCopy(buf, 0, piece, 0, read);
                yield return piece;
            }
        }
        else
        {
            if (leftover.Length > 0) yield return leftover;
            var buf = new byte[16 * 1024];
            while (true)
            {
                var read = await ownedConn.Ssl.ReadAsync(buf, cancellationToken);
                if (read == 0) break;
                var piece = new byte[read];
                Buffer.BlockCopy(buf, 0, piece, 0, read);
                yield return piece;
            }
        }
    }

    private sealed class BufferedStreamReader
    {
        private readonly Stream _stream;
        private readonly List<byte> _buf = [];
        private readonly byte[] _temp = new byte[16 * 1024];

        public BufferedStreamReader(Stream stream, byte[] initial)
        {
            _stream = stream;
            if (initial.Length > 0) _buf.AddRange(initial);
        }

        public async Task<string?> ReadLineAsync(CancellationToken ct)
        {
            while (true)
            {
                for (var i = 0; i < _buf.Count - 1; i++)
                {
                    if (_buf[i] == (byte)'\r' && _buf[i + 1] == (byte)'\n')
                    {
                        var line = Encoding.ASCII.GetString(_buf.GetRange(0, i).ToArray());
                        _buf.RemoveRange(0, i + 2);
                        return line;
                    }
                }
                var read = await _stream.ReadAsync(_temp, ct);
                if (read == 0) return null;
                for (var i = 0; i < read; i++) _buf.Add(_temp[i]);
            }
        }

        public async Task<byte[]> ReadUpToAsync(int max, CancellationToken ct)
        {
            if (_buf.Count == 0)
            {
                var read = await _stream.ReadAsync(_temp.AsMemory(0, Math.Min(_temp.Length, max)), ct);
                if (read == 0) return [];
                var outBytes = new byte[read];
                Buffer.BlockCopy(_temp, 0, outBytes, 0, read);
                return outBytes;
            }
            var take = Math.Min(_buf.Count, max);
            var slice = _buf.GetRange(0, take).ToArray();
            _buf.RemoveRange(0, take);
            return slice;
        }

        public async Task ReadExactAsync(int count, CancellationToken ct)
        {
            while (_buf.Count < count)
            {
                var read = await _stream.ReadAsync(_temp, ct);
                if (read == 0) throw HostEngineException.Cut();
                for (var i = 0; i < read; i++) _buf.Add(_temp[i]);
            }
            _buf.RemoveRange(0, count);
        }
    }

    private static int FindHeaderEnd(List<byte> buf)
    {
        for (var i = 0; i <= buf.Count - 4; i++)
        {
            if (buf[i] == '\r' && buf[i + 1] == '\n' && buf[i + 2] == '\r' && buf[i + 3] == '\n')
                return i;
        }
        return -1;
    }

    public static string FormatHostHeader(string host, int port) =>
        host.Contains(':') && !host.StartsWith('[') ? $"[{host}]:{port}" : $"{host}:{port}";
}

/// <summary>
/// Manages authenticated requests to one paired Portato host over pinned TLS 1.3 (direct TCP + mDNS + Cloudflare Relay).
/// </summary>
public sealed class RemoteHostEngine
{
    private const int MaxErrorBodyBytes = 64 * 1024;
    private readonly PairedHost _host;
    private readonly Func<HostSecrets?> _readSecrets;
    private readonly Func<string> _deviceName;
    private readonly string _deviceId;
    private readonly Action<string, string?, RelayConfig?, bool>? _onPingLearned;

    public RemoteHostEngine(
        PairedHost host,
        Func<HostSecrets?> readSecrets,
        Func<string> deviceName,
        string deviceId,
        Action<string, string?, RelayConfig?, bool>? onPingLearned = null)
    {
        _host = host;
        _readSecrets = readSecrets;
        _deviceName = deviceName;
        _deviceId = deviceId;
        _onPingLearned = onPingLearned;
    }

    public async Task<EngineOffReason?> PingAsync(CancellationToken cancellationToken = default)
    {
        var reply = await StreamAsync("GET", "/remote/ping", null, TimeSpan.FromSeconds(5), cancellationToken);
        var json = await reply.ReadJsonAsync(cancellationToken);
        if (reply.Status is < 200 or >= 300 || json?["ok"]?.GetValue<bool>() != true)
            throw HostEngineException.Link(LinkProblem.Unreachable);

        var name = json["name"]?.GetValue<string>() ?? _host.Name;
        var kind = json["deviceKind"]?.GetValue<string>();
        var relayObj = json["relay"];
        var relayKnown = json is JsonObject jo && jo.ContainsKey("relay");
        var relay = relayKnown && relayObj is not null ? RelayAddress.TryParseRoute(relayObj) : null;
        _onPingLearned?.Invoke(name, kind, relay, relayKnown && relayObj is null);

        if (json["engineRunning"]?.GetValue<bool>() == true) return null;
        return EngineOffReasonExtensions.FromRawValue(json["engine"]?.GetValue<string>());
    }

    public Task WarmUpAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;

    public async Task SendAndDrainAsync(
        string method,
        string path,
        JsonNode? body,
        TimeSpan limit,
        CancellationToken cancellationToken = default)
    {
        var reply = await StreamAsync(method, path, body, limit, cancellationToken);
        using var drainCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        drainCts.CancelAfter(limit);
        await using var enumerator = reply.Body.GetAsyncEnumerator(drainCts.Token);
        try
        {
            var drained = 0;
            while (drained < MaxErrorBodyBytes && await enumerator.MoveNextAsync())
            {
                drained += enumerator.Current.Length;
            }
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            throw HostEngineException.Timeout();
        }
    }

    public async Task<ModelReply> StreamAsync(
        string method,
        string path,
        JsonNode? body,
        TimeSpan limit,
        CancellationToken cancellationToken = default)
    {
        var secrets = _readSecrets() ?? throw HostEngineException.Link(LinkProblem.NotPaired);
        var conn = await ReachAsync(secrets.Relay, limit, cancellationToken);
        var authHeaders = new List<(string, string)>
        {
            ("Authorization", $"Bearer {secrets.Token}"),
            ("x-portato-device-name", Uri.EscapeDataString(_deviceName())),
            ("x-portato-device-host-id", _deviceId)
        };

        try
        {
            using var headCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            headCts.CancelAfter(limit);
            await PinnedTlsTransport.WriteHttpRequestAsync(
                conn.Ssl, method, path, conn.HostHeader, authHeaders, body, keepAlive: false, headCts.Token);
            var (status, respHeaders, respBody) = await PinnedTlsTransport.ReadHttpHeadAndStreamAsync(
                conn, method, headCts.Token, cancellationToken);

            if (status is 401 or 403 or 503)
            {
                using var ms = new MemoryStream();
                await foreach (var piece in respBody.WithCancellation(headCts.Token))
                {
                    var remaining = MaxErrorBodyBytes - (int)ms.Length;
                    if (remaining <= 0) break;
                    var toWrite = Math.Min(piece.Length, remaining);
                    ms.Write(piece, 0, toWrite);
                    if (ms.Length >= MaxErrorBodyBytes) break;
                }
                var errBytes = ms.ToArray();
                var errJson = errBytes.Length > 0 ? TryParseJson(errBytes) : null;
                if (MapGatewayRefusal(status, errJson) is { } refusal) throw refusal;
                return new ModelReply(status, respHeaders, SingleChunk(errBytes));
            }

            return new ModelReply(status, respHeaders, respBody);
        }
        catch (HostEngineException)
        {
            conn.Dispose();
            throw;
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            conn.Dispose();
            throw HostEngineException.Timeout();
        }
        catch (OperationCanceledException)
        {
            conn.Dispose();
            throw;
        }
        catch
        {
            conn.Dispose();
            throw HostEngineException.Cut();
        }
    }

    private async Task<PinnedTlsTransport.TlsConnection> ReachAsync(
        RelayConfig? relay,
        TimeSpan limit,
        CancellationToken cancellationToken)
    {
        var dialTimeout = limit < TimeSpan.FromSeconds(5) ? limit : TimeSpan.FromSeconds(5);

        // 1. Direct saved addresses
        foreach (var addr in _host.Addresses)
        {
            try
            {
                return await PinnedTlsTransport.ConnectDirectAsync(addr, _host.Port, _host.Fingerprint, dialTimeout, cancellationToken);
            }
            catch (HostEngineException hex) when (hex.LinkProblem == LinkProblem.IdentityChanged)
            {
                throw;
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                throw;
            }
            catch
            {
                // Try next address
            }
        }

        // 2. mDNS fallback on LAN
        var nearby = await MdnsBrowser.FindAsync(_host.Id, TimeSpan.FromSeconds(2), cancellationToken);
        if (nearby?.Addresses is { Count: > 0 } && nearby.Port > 0)
        {
            foreach (var addr in nearby.Addresses)
            {
                try
                {
                    return await PinnedTlsTransport.ConnectDirectAsync(addr, nearby.Port, _host.Fingerprint, dialTimeout, cancellationToken);
                }
                catch (HostEngineException hex) when (hex.LinkProblem == LinkProblem.IdentityChanged)
                {
                    throw;
                }
                catch
                {
                    // Try next
                }
            }
        }

        // 3. Cloudflare Relay fallback
        if (relay is not null)
        {
            try
            {
                return await PinnedTlsTransport.ConnectRelayAsync(relay, _host.Fingerprint, dialTimeout, cancellationToken);
            }
            catch (HostEngineException hex) when (hex.LinkProblem == LinkProblem.IdentityChanged)
            {
                throw;
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                throw;
            }
            catch
            {
                throw HostEngineException.Link(LinkProblem.HostOffline);
            }
        }

        throw HostEngineException.Link(LinkProblem.Unreachable);
    }

    private static HostEngineException? MapGatewayRefusal(int status, JsonNode? answer)
    {
        var type = answer?["error"]?["type"]?.GetValue<string>();
        return (status, type) switch
        {
            (401, _) => HostEngineException.Link(LinkProblem.NotPaired),
            (403, "sharing_disabled") => HostEngineException.Link(LinkProblem.SharingOff),
            (503, "engine_unavailable") => HostEngineException.Engine(
                EngineOffReasonExtensions.FromRawValue(answer?["error"]?["engine"]?.GetValue<string>())),
            _ => null
        };
    }

    private static JsonNode? TryParseJson(byte[] data)
    {
        try { return JsonNode.Parse(data); } catch { return null; }
    }

    private static async IAsyncEnumerable<byte[]> SingleChunk(byte[] bytes)
    {
        if (bytes.Length > 0) yield return bytes;
        await Task.CompletedTask;
    }
}
