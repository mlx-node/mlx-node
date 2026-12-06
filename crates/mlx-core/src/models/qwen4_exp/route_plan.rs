//! Dense expert IDs permit linear assignment planning without hash lookups.
//! Keep the existing last-use group order and assignment order exactly.

pub fn expert_order(ids: &[u32], experts: usize) -> Result<Vec<u32>, &'static str> {
    let mut last = vec![usize::MAX; experts];
    for (assignment, &expert) in ids.iter().enumerate() {
        *last
            .get_mut(expert as usize)
            .ok_or("Expert ID exceeds configured count")? = assignment;
    }
    let mut order = last
        .iter()
        .enumerate()
        .filter_map(|(e, &position)| (position != usize::MAX).then_some(e as u32))
        .collect::<Vec<_>>();
    order.sort_unstable_by_key(|&e| last[e as usize]);
    Ok(order)
}

pub fn assignment_groups(
    ids: &[u32],
    order: &[u32],
    experts: usize,
    capacity: usize,
) -> Result<Vec<Vec<usize>>, &'static str> {
    if capacity == 0 {
        return Err("Expert slot capacity must be positive");
    }
    let mut group_of = vec![usize::MAX; experts];
    for (position, &expert) in order.iter().enumerate() {
        let group = group_of
            .get_mut(expert as usize)
            .ok_or("Expert ID exceeds configured count")?;
        if *group != usize::MAX {
            return Err("Expert order contains a duplicate");
        }
        *group = position / capacity;
    }
    let mut groups = vec![Vec::new(); order.len().div_ceil(capacity)];
    for (assignment, &expert) in ids.iter().enumerate() {
        let &group = group_of
            .get(expert as usize)
            .ok_or("Expert ID exceeds configured count")?;
        groups
            .get_mut(group)
            .ok_or("Assignment missing from expert order")?
            .push(assignment);
    }
    Ok(groups)
}
