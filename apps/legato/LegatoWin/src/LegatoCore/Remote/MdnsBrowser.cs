using System.Buffers.Binary;
using System.Net;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Text;
using LegatoCore.Model;

namespace LegatoCore.Remote;

/// <summary>
/// Pure .NET UDP multicast (224.0.0.251:5353) mDNS / DNS-SD browser for <c>_portato._tcp.local.</c>
/// parsing TXT records (<c>v, id, fp, cap, name, pair, hw</c>), SRV, PTR, A, and AAAA records.
/// </summary>
public sealed class MdnsBrowser : IDisposable
{
    public const string MulticastAddress = "224.0.0.251";
    public const int MulticastPort = 5353;
    public const string ServiceType = "_portato._tcp.local";

    public const ushort DnsTypeA = 1;
    public const ushort DnsTypePtr = 12;
    public const ushort DnsTypeTxt = 16;
    public const ushort DnsTypeAaaa = 28;
    public const ushort DnsTypeSrv = 33;
    public const ushort DnsClassIn = 1;

    private const int DnsHeaderLength = 12;
    private const int MaxPointerJumps = 32;
    private const int MaxDnsNameWireBytes = 255;

    private sealed class ServiceEntry
    {
        public required string InstanceName { get; init; }
        public string? TargetHost { get; set; }
        public int Port { get; set; }
        public Dictionary<string, string>? Txt { get; set; }
        public DateTimeOffset ExpiresAt { get; set; }
    }

    private sealed class AddressEntry
    {
        public required string Address { get; init; }
        public DateTimeOffset ExpiresAt { get; set; }
    }

    private readonly object _lock = new();
    private readonly Dictionary<string, ServiceEntry> _services = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, List<AddressEntry>> _hostAddresses = new(StringComparer.OrdinalIgnoreCase);
    private readonly List<UdpClient> _sockets = [];
    private CancellationTokenSource? _cts;
    private Task? _loopTask;
    private IReadOnlyList<NearbyHost> _hosts = [];

    public event Action<IReadOnlyList<NearbyHost>>? HostsChanged;

    public IReadOnlyList<NearbyHost> Hosts
    {
        get { lock (_lock) return _hosts; }
    }

    public void Start()
    {
        CancellationTokenSource cts;
        CancellationToken token;
        lock (_lock)
        {
            if (_cts is not null) return;
            cts = new CancellationTokenSource();
            _cts = cts;
            token = cts.Token;
        }

        var multicastIp = IPAddress.Parse(MulticastAddress);
        var interfaces = GetCandidateIpv4Interfaces();
        var created = new List<UdpClient>();

        if (interfaces.Count == 0)
        {
            var client = CreateMulticastSocket(null, multicastIp);
            if (client is not null) created.Add(client);
        }
        else
        {
            foreach (var ip in interfaces)
            {
                var client = CreateMulticastSocket(ip, multicastIp);
                if (client is not null) created.Add(client);
            }
            if (created.Count == 0)
            {
                var fallback = CreateMulticastSocket(null, multicastIp);
                if (fallback is not null) created.Add(fallback);
            }
        }

        var runSockets = created.ToArray();
        lock (_lock)
        {
            // Verify this exact run instance is still active before publishing its sockets.
            if (!ReferenceEquals(_cts, cts) || token.IsCancellationRequested)
            {
                foreach (var s in runSockets)
                {
                    try { s.Dispose(); } catch { }
                }
                return;
            }
            _sockets.AddRange(runSockets);
            _loopTask = Task.Run(() => RunLoopsAsync(cts, runSockets, token), token);
        }
    }

    public void Stop()
    {
        CancellationTokenSource? cts;
        List<UdpClient> sockets;
        lock (_lock)
        {
            cts = _cts;
            _cts = null;
            sockets = [.. _sockets];
            _sockets.Clear();
            _services.Clear();
            _hostAddresses.Clear();
            _hosts = [];
        }

        try { cts?.Cancel(); } catch { }
        foreach (var s in sockets)
        {
            try { s.Dispose(); } catch { }
        }
        cts?.Dispose();
    }

    public void Dispose() => Stop();

    /// <summary>Looks for one host by id on the LAN within <paramref name="timeout"/>.</summary>
    public static async Task<NearbyHost?> FindAsync(
        string hostId,
        TimeSpan timeout,
        CancellationToken cancellationToken = default)
    {
        using var browser = new MdnsBrowser();
        var tcs = new TaskCompletionSource<NearbyHost?>(TaskCreationOptions.RunContinuationsAsynchronously);
        browser.HostsChanged += list =>
        {
            var match = list.FirstOrDefault(h => h.Id == hostId && h.Port > 0 && h.Addresses is { Count: > 0 });
            if (match is not null) tcs.TrySetResult(match);
        };
        browser.Start();

        using var linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        linked.CancelAfter(timeout);
        using var reg = linked.Token.Register(() => tcs.TrySetResult(null));
        return await tcs.Task;
    }

    /// <summary>Feeds a raw mDNS UDP datagram (exposed for deterministic unit testing).</summary>
    public void ProcessPacket(ReadOnlySpan<byte> datagram, string? senderAddress = null, DateTimeOffset? now = null)
    {
        var packet = DecodePacket(datagram);
        if (packet is null || !packet.IsResponse) return;

        var ts = now ?? DateTimeOffset.UtcNow;
        var allRecords = packet.Answers.Concat(packet.Additionals).ToList();
        var changed = false;
        var touchedKeys = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        lock (_lock)
        {
            foreach (var rec in allRecords)
            {
                if (rec.Type == DnsTypePtr && NormalizeName(rec.Name) == ServiceType && rec.Target is not null)
                {
                    var instance = NormalizeName(rec.Target);
                    if (rec.Ttl == 0)
                    {
                        if (_services.Remove(instance)) changed = true;
                        touchedKeys.Remove(instance);
                    }
                    else if (!_services.ContainsKey(instance))
                    {
                        _services[instance] = new ServiceEntry
                        {
                            InstanceName = rec.Target,
                            ExpiresAt = ts.AddSeconds(rec.Ttl)
                        };
                        touchedKeys.Add(instance);
                        changed = true;
                    }
                    else
                    {
                        _services[instance].ExpiresAt = ts.AddSeconds(rec.Ttl);
                        touchedKeys.Add(instance);
                    }
                }
                else if (rec.Type == DnsTypeSrv && NormalizeName(rec.Name).EndsWith("." + ServiceType, StringComparison.Ordinal))
                {
                    var key = NormalizeName(rec.Name);
                    if (rec.Ttl == 0)
                    {
                        if (_services.Remove(key)) changed = true;
                        touchedKeys.Remove(key);
                    }
                    else
                    {
                        if (!_services.TryGetValue(key, out var entry))
                        {
                            entry = new ServiceEntry { InstanceName = rec.Name };
                            _services[key] = entry;
                        }
                        entry.TargetHost = rec.Target;
                        entry.Port = rec.Port;
                        entry.ExpiresAt = ts.AddSeconds(rec.Ttl);
                        touchedKeys.Add(key);
                        changed = true;
                    }
                }
                else if (rec.Type == DnsTypeTxt && NormalizeName(rec.Name).EndsWith("." + ServiceType, StringComparison.Ordinal))
                {
                    var key = NormalizeName(rec.Name);
                    if (rec.Ttl == 0)
                    {
                        if (_services.Remove(key)) changed = true;
                        touchedKeys.Remove(key);
                    }
                    else
                    {
                        if (!_services.TryGetValue(key, out var entry))
                        {
                            entry = new ServiceEntry { InstanceName = rec.Name };
                            _services[key] = entry;
                        }
                        entry.Txt = rec.Txt;
                        entry.ExpiresAt = ts.AddSeconds(rec.Ttl);
                        touchedKeys.Add(key);
                        changed = true;
                    }
                }
                else if (rec.Type is DnsTypeA or DnsTypeAaaa && rec.Address is not null)
                {
                    var hostKey = NormalizeName(rec.Name);
                    if (!_hostAddresses.TryGetValue(hostKey, out var list))
                    {
                        list = [];
                        _hostAddresses[hostKey] = list;
                    }
                    list.RemoveAll(a => a.Address == rec.Address);
                    if (rec.Ttl > 0)
                    {
                        list.Add(new AddressEntry { Address = rec.Address, ExpiresAt = ts.AddSeconds(rec.Ttl) });
                    }
                    changed = true;
                }
            }

            // Fallback sender IP only for services touched by this packet if SRV target has no A/AAAA yet
            if (!string.IsNullOrEmpty(senderAddress) && touchedKeys.Count > 0)
            {
                foreach (var key in touchedKeys)
                {
                    if (!_services.TryGetValue(key, out var entry) || entry.TargetHost is null) continue;
                    var hostKey = NormalizeName(entry.TargetHost);
                    if (!_hostAddresses.TryGetValue(hostKey, out var list) || list.Count == 0)
                    {
                        _hostAddresses[hostKey] = [new AddressEntry { Address = senderAddress, ExpiresAt = ts.AddSeconds(45) }];
                        changed = true;
                    }
                }
            }

            if (changed)
            {
                RebuildHostsLocked(ts);
            }
        }
    }

    /// <summary>Parses a Portato mDNS TXT record dictionary into a NearbyHost.</summary>
    public static NearbyHost? ParseNearbyHost(
        IReadOnlyDictionary<string, string> txt,
        string serviceName,
        IReadOnlyList<string>? addresses = null,
        int port = 0)
    {
        if (!txt.TryGetValue("v", out var version) || version != "1") return null;
        if (!txt.TryGetValue("id", out var id) || !HostProof.IsHostId(id)) return null;
        var name = txt.TryGetValue("name", out var n) && !string.IsNullOrEmpty(n) ? n : serviceName;
        var shares = txt.TryGetValue("cap", out var cap)
            && cap.Split(',', StringSplitOptions.RemoveEmptyEntries)
                .Any(c => RemoteScopeExtensions.TryParse(c.Trim(), out _));
        var pairOpen = txt.TryGetValue("pair", out var pair) && pair == "1";
        txt.TryGetValue("hw", out var hw);

        return new NearbyHost(
            Id: id,
            Name: name,
            DeviceKind: DeviceKindExtensions.FromBonjourHardwareLabel(hw),
            CanPair: shares || pairOpen,
            Addresses: addresses,
            Port: port);
    }

    private void RebuildHostsLocked(DateTimeOffset now)
    {
        foreach (var key in _services.Where(kv => kv.Value.ExpiresAt <= now).Select(kv => kv.Key).ToList())
            _services.Remove(key);
        foreach (var list in _hostAddresses.Values)
            list.RemoveAll(a => a.ExpiresAt <= now);

        var known = new Dictionary<string, NearbyHost>(StringComparer.Ordinal);
        foreach (var entry in _services.Values)
        {
            if (entry.Txt is null) continue;
            var serviceLabel = entry.InstanceName.Split('.')[0];
            List<string>? addresses = null;
            if (entry.TargetHost is not null
                && _hostAddresses.TryGetValue(NormalizeName(entry.TargetHost), out var addrList)
                && addrList.Count > 0)
            {
                addresses = addrList.Select(a => a.Address).Distinct(StringComparer.Ordinal).ToList();
            }

            if (ParseNearbyHost(entry.Txt, serviceLabel, addresses, entry.Port) is { } host)
                known[host.Id] = host;
        }

        var next = known.Values
            .OrderBy(h => h.Name.ToLowerInvariant(), StringComparer.Ordinal)
            .ThenBy(h => h.Id, StringComparer.Ordinal)
            .ToArray();

        if (!_hosts.SequenceEqual(next))
        {
            _hosts = next;
            var handler = HostsChanged;
            if (handler is not null)
                Task.Run(() => handler(next));
        }
    }

    private async Task RunLoopsAsync(CancellationTokenSource runCts, UdpClient[] sockets, CancellationToken token)
    {
        var queryBytes = EncodePtrQuery(ServiceType);
        var multicastEp = new IPEndPoint(IPAddress.Parse(MulticastAddress), MulticastPort);

        var tasks = new List<Task>(sockets.Length + 1);
        foreach (var sock in sockets)
        {
            tasks.Add(ReceiveLoopAsync(runCts, sock, token));
        }
        tasks.Add(QueryAndSweepLoopAsync(runCts, sockets, queryBytes, multicastEp, token));

        try { await Task.WhenAll(tasks); }
        catch (OperationCanceledException) { }
    }

    private async Task ReceiveLoopAsync(CancellationTokenSource runCts, UdpClient client, CancellationToken token)
    {
        while (!token.IsCancellationRequested)
        {
            try
            {
                var result = await client.ReceiveAsync(token);
                lock (_lock)
                {
                    if (!ReferenceEquals(_cts, runCts)) return;
                }
                ProcessPacket(result.Buffer, result.RemoteEndPoint.Address.ToString());
            }
            catch (OperationCanceledException)
            {
                break;
            }
            catch (ObjectDisposedException)
            {
                break;
            }
            catch
            {
                await Task.Delay(250, token);
            }
        }
    }

    private async Task QueryAndSweepLoopAsync(
        CancellationTokenSource runCts,
        UdpClient[] sockets,
        byte[] queryBytes,
        IPEndPoint multicastEp,
        CancellationToken token)
    {
        var lastQuery = DateTimeOffset.MinValue;
        while (!token.IsCancellationRequested)
        {
            lock (_lock)
            {
                if (!ReferenceEquals(_cts, runCts)) return;
            }
            var now = DateTimeOffset.UtcNow;
            if (now - lastQuery >= TimeSpan.FromSeconds(15))
            {
                lastQuery = now;
                foreach (var sock in sockets)
                {
                    try { await sock.SendAsync(queryBytes, multicastEp, token); } catch { }
                }
            }

            lock (_lock) RebuildHostsLocked(now);

            try { await Task.Delay(TimeSpan.FromSeconds(5), token); }
            catch (OperationCanceledException) { break; }
        }
    }

    private static UdpClient? CreateMulticastSocket(IPAddress? localIp, IPAddress multicastIp)
    {
        try
        {
            var client = new UdpClient(AddressFamily.InterNetwork);
            client.Client.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
            client.ExclusiveAddressUse = false;
            client.Client.Bind(new IPEndPoint(localIp ?? IPAddress.Any, MulticastPort));
            if (localIp is not null)
                client.JoinMulticastGroup(multicastIp, localIp);
            else
                client.JoinMulticastGroup(multicastIp);
            return client;
        }
        catch
        {
            return null;
        }
    }

    private static List<IPAddress> GetCandidateIpv4Interfaces()
    {
        var ips = new List<IPAddress>();
        try
        {
            foreach (var nic in NetworkInterface.GetAllNetworkInterfaces())
            {
                if (nic.OperationalStatus != OperationalStatus.Up) continue;
                if (nic.NetworkInterfaceType is NetworkInterfaceType.Loopback or NetworkInterfaceType.Tunnel) continue;
                if (!nic.SupportsMulticast) continue;
                foreach (var ua in nic.GetIPProperties().UnicastAddresses)
                {
                    if (ua.Address.AddressFamily == AddressFamily.InterNetwork && !IPAddress.IsLoopback(ua.Address))
                        ips.Add(ua.Address);
                }
            }
        }
        catch
        {
            // Fall back to IPAddress.Any
        }
        return ips;
    }

    // -----------------------------------------------------------------------
    // DNS Wire Codec (RFC 6762 / RFC 6763)
    // -----------------------------------------------------------------------

    public sealed record DnsResourceRecord(
        string Name,
        ushort Type,
        uint Ttl,
        string? Target = null,
        int Port = 0,
        string? Address = null,
        Dictionary<string, string>? Txt = null);

    public sealed record DecodedDnsPacket(
        bool IsResponse,
        List<DnsResourceRecord> Answers,
        List<DnsResourceRecord> Additionals);

    public static byte[] EncodePtrQuery(string serviceName)
    {
        var nameBytes = EncodeDnsName(serviceName);
        var buf = new byte[DnsHeaderLength + nameBytes.Length + 4];
        BinaryPrimitives.WriteUInt16BigEndian(buf.AsSpan(4, 2), 1); // QDCOUNT = 1
        nameBytes.CopyTo(buf, DnsHeaderLength);
        var tail = DnsHeaderLength + nameBytes.Length;
        BinaryPrimitives.WriteUInt16BigEndian(buf.AsSpan(tail, 2), DnsTypePtr);
        BinaryPrimitives.WriteUInt16BigEndian(buf.AsSpan(tail + 2, 2), DnsClassIn);
        return buf;
    }

    public static byte[] EncodeDnsName(string name)
    {
        var trimmed = name.TrimEnd('.');
        if (trimmed.Length == 0) return [0];
        using var ms = new MemoryStream();
        foreach (var label in trimmed.Split('.'))
        {
            var bytes = Encoding.UTF8.GetBytes(label);
            ms.WriteByte((byte)bytes.Length);
            ms.Write(bytes);
        }
        ms.WriteByte(0);
        return ms.ToArray();
    }

    public static DecodedDnsPacket? DecodePacket(ReadOnlySpan<byte> buf)
    {
        if (buf.Length < DnsHeaderLength) return null;
        var flags = BinaryPrimitives.ReadUInt16BigEndian(buf.Slice(2, 2));
        var qdcount = BinaryPrimitives.ReadUInt16BigEndian(buf.Slice(4, 2));
        var ancount = BinaryPrimitives.ReadUInt16BigEndian(buf.Slice(6, 2));
        var nscount = BinaryPrimitives.ReadUInt16BigEndian(buf.Slice(8, 2));
        var arcount = BinaryPrimitives.ReadUInt16BigEndian(buf.Slice(10, 2));

        var offset = DnsHeaderLength;
        for (var i = 0; i < qdcount; i++)
        {
            if (!TryDecodeName(buf, offset, buf.Length, out _, out offset)) return null;
            if (offset + 4 > buf.Length) return null;
            offset += 4;
        }

        if (!TryDecodeSection(buf, offset, ancount, out var answers, out offset)) return null;
        if (!TryDecodeSection(buf, offset, nscount, out _, out offset)) return null;
        if (!TryDecodeSection(buf, offset, arcount, out var additionals, out _)) return null;

        return new DecodedDnsPacket((flags & 0x8000) != 0, answers, additionals);
    }

    private static bool TryDecodeSection(
        ReadOnlySpan<byte> buf,
        int offset,
        int count,
        out List<DnsResourceRecord> records,
        out int nextOffset)
    {
        records = [];
        nextOffset = offset;
        for (var i = 0; i < count; i++)
        {
            if (!TryDecodeName(buf, offset, buf.Length, out var name, out offset)) return false;
            if (offset + 10 > buf.Length) return false;
            var type = BinaryPrimitives.ReadUInt16BigEndian(buf.Slice(offset, 2));
            var ttl = BinaryPrimitives.ReadUInt32BigEndian(buf.Slice(offset + 4, 4));
            var rdlen = BinaryPrimitives.ReadUInt16BigEndian(buf.Slice(offset + 8, 2));
            var rdataStart = offset + 10;
            var rdataEnd = rdataStart + rdlen;
            if (rdataEnd > buf.Length) return false;

            switch (type)
            {
                case DnsTypeA when rdlen == 4:
                    records.Add(new DnsResourceRecord(name, type, ttl, Address: new IPAddress(buf.Slice(rdataStart, 4)).ToString()));
                    break;
                case DnsTypeAaaa when rdlen == 16:
                    var ip6 = new IPAddress(buf.Slice(rdataStart, 16));
                    if (!ip6.IsIPv6LinkLocal)
                        records.Add(new DnsResourceRecord(name, type, ttl, Address: ip6.ToString()));
                    break;
                case DnsTypePtr:
                    if (!TryDecodeName(buf, rdataStart, rdataEnd, out var ptrTarget, out var ptrEnd) || ptrEnd != rdataEnd)
                        return false;
                    records.Add(new DnsResourceRecord(name, type, ttl, Target: ptrTarget));
                    break;
                case DnsTypeTxt:
                    var txt = DecodeTxtData(buf.Slice(rdataStart, rdlen));
                    if (txt is null) return false;
                    records.Add(new DnsResourceRecord(name, type, ttl, Txt: txt));
                    break;
                case DnsTypeSrv when rdlen >= 7:
                    var port = BinaryPrimitives.ReadUInt16BigEndian(buf.Slice(rdataStart + 4, 2));
                    if (!TryDecodeName(buf, rdataStart + 6, rdataEnd, out var srvTarget, out var srvEnd) || srvEnd != rdataEnd)
                        return false;
                    records.Add(new DnsResourceRecord(name, type, ttl, Target: srvTarget, Port: port));
                    break;
            }
            offset = rdataEnd;
        }
        nextOffset = offset;
        return true;
    }

    public static Dictionary<string, string>? DecodeTxtData(ReadOnlySpan<byte> rdata)
    {
        var result = new Dictionary<string, string>(StringComparer.Ordinal);
        var offset = 0;
        while (offset < rdata.Length)
        {
            var len = rdata[offset++];
            if (offset + len > rdata.Length) return null;
            if (len == 0) continue;
            var raw = Encoding.UTF8.GetString(rdata.Slice(offset, len));
            offset += len;
            var eq = raw.IndexOf('=');
            if (eq == 0) continue;
            var key = eq < 0 ? raw : raw[..eq];
            var val = eq < 0 ? "" : raw[(eq + 1)..];
            result.TryAdd(key, val);
        }
        return result;
    }

    private static bool TryDecodeName(
        ReadOnlySpan<byte> buf,
        int startOffset,
        int maxInlineEnd,
        out string name,
        out int nextOffset)
    {
        name = "";
        nextOffset = startOffset;
        if (startOffset < 0 || startOffset >= maxInlineEnd || maxInlineEnd > buf.Length) return false;

        var labels = new List<string>();
        var visited = new HashSet<int>();
        var offset = startOffset;
        var endOffset = startOffset;
        var jumped = false;
        var jumps = 0;
        var wireLen = 0;

        while (true)
        {
            var limit = jumped ? buf.Length : maxInlineEnd;
            if (offset < 0 || offset >= limit || !visited.Add(offset)) return false;

            var len = buf[offset];
            var tag = len & 0xC0;
            if (tag == 0x00)
            {
                if (len == 0)
                {
                    if (!jumped) endOffset = offset + 1;
                    break;
                }
                var next = offset + 1 + len;
                if (next > limit) return false;
                wireLen += 1 + len;
                if (wireLen > MaxDnsNameWireBytes - 1) return false;
                labels.Add(Encoding.UTF8.GetString(buf.Slice(offset + 1, len)));
                offset = next;
            }
            else if (tag == 0xC0)
            {
                if (offset + 2 > limit) return false;
                if (++jumps > MaxPointerJumps) return false;
                var ptr = ((len & 0x3F) << 8) | buf[offset + 1];
                if (ptr < DnsHeaderLength || ptr >= buf.Length || visited.Contains(ptr)) return false;
                if (!jumped)
                {
                    endOffset = offset + 2;
                    jumped = true;
                }
                offset = ptr;
            }
            else
            {
                return false;
            }
        }

        name = string.Join('.', labels);
        nextOffset = endOffset;
        return true;
    }

    private static string NormalizeName(string name) => name.TrimEnd('.').ToLowerInvariant();
}
