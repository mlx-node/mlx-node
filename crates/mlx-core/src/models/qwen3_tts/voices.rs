//! Prepared reference conditions, keyed by their inputs and shared by voice ids.
//! Ids stay bounded FIFO. A condition lives while an id holds it or while the
//! LRU content cache keeps it, so a repeated reference skips preparation even
//! after its earlier ids were released.
use std::collections::{HashMap, VecDeque};

pub type VoiceKey = [u8; 32];

pub struct Limits {
    pub ids: usize,
    pub entries: usize,
    pub bytes: u64,
}

struct Slot<V> {
    value: V,
    bytes: u64,
    ids: usize,
    cached: bool,
}

pub struct VoiceStore<V> {
    limits: Limits,
    slots: HashMap<VoiceKey, Slot<V>>,
    ids: HashMap<String, VoiceKey>,
    id_order: VecDeque<String>,
    lru: VecDeque<VoiceKey>,
    cached_bytes: u64,
}

impl<V> VoiceStore<V> {
    pub fn new(limits: Limits) -> Self {
        Self {
            limits,
            slots: HashMap::new(),
            ids: HashMap::new(),
            id_order: VecDeque::new(),
            lru: VecDeque::new(),
            cached_bytes: 0,
        }
    }

    /// A new id for an already prepared condition, or `None` on a miss.
    pub fn reuse(&mut self, key: VoiceKey) -> Option<String> {
        self.slots.contains_key(&key).then(|| self.bind(key))
    }

    /// Store a condition prepared after a miss and return its first id.
    pub fn insert(&mut self, key: VoiceKey, value: V, bytes: u64) -> String {
        self.slots.insert(
            key,
            Slot {
                value,
                bytes,
                ids: 0,
                cached: false,
            },
        );
        self.bind(key)
    }

    pub fn get(&self, id: &str) -> Option<&V> {
        self.ids
            .get(id)
            .and_then(|key| self.slots.get(key))
            .map(|slot| &slot.value)
    }

    pub fn ids(&self) -> impl Iterator<Item = String> + '_ {
        self.ids.keys().cloned()
    }

    /// Drops the id only. Its condition stays while the cache keeps it.
    pub fn release(&mut self, id: &str) {
        let Some(key) = self.ids.remove(id) else {
            return;
        };
        if let Some(index) = self.id_order.iter().position(|v| v == id) {
            self.id_order.remove(index);
        }
        if let Some(slot) = self.slots.get_mut(&key) {
            slot.ids = slot.ids.saturating_sub(1);
            if slot.ids == 0 && !slot.cached {
                self.slots.remove(&key);
            }
        }
    }

    // The id is attached before cache eviction runs, so an entry too large to
    // cache still lives as long as its id.
    fn bind(&mut self, key: VoiceKey) -> String {
        let id = uuid::Uuid::new_v4().to_string();
        if let Some(slot) = self.slots.get_mut(&key) {
            slot.ids += 1;
        }
        self.ids.insert(id.clone(), key);
        self.id_order.push_back(id.clone());
        self.admit(key);
        while self.id_order.len() > self.limits.ids {
            match self.id_order.front().cloned() {
                Some(oldest) => self.release(&oldest),
                None => break,
            }
        }
        id
    }

    fn admit(&mut self, key: VoiceKey) {
        let Some(slot) = self.slots.get_mut(&key) else {
            return;
        };
        if slot.cached {
            if let Some(index) = self.lru.iter().position(|k| *k == key) {
                self.lru.remove(index);
            }
            self.lru.push_back(key);
            return;
        }
        if self.limits.entries == 0 || slot.bytes > self.limits.bytes {
            return;
        }
        slot.cached = true;
        self.cached_bytes += slot.bytes;
        self.lru.push_back(key);
        while self.lru.len() > self.limits.entries || self.cached_bytes > self.limits.bytes {
            let Some(oldest) = self.lru.pop_front() else {
                break;
            };
            if let Some(slot) = self.slots.get_mut(&oldest) {
                slot.cached = false;
                self.cached_bytes -= slot.bytes;
                if slot.ids == 0 {
                    self.slots.remove(&oldest);
                }
            }
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[doc(hidden)]
    pub fn usage(&self) -> (usize, usize, u64, usize) {
        (
            self.slots.len(),
            self.lru.len(),
            self.cached_bytes,
            self.ids.len(),
        )
    }
}
