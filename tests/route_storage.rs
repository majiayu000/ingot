use ingot::route;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Count;
thread_local! { static COUNT: Cell<Option<usize>> = const { Cell::new(None) }; }
fn track() {
    let _ = COUNT.try_with(|slot| {
        if let Some(n) = slot.get() {
            slot.set(Some(n + 1));
        }
    });
}
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        track();
        unsafe { System.alloc(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        track();
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
    }
}
#[global_allocator]
static A: Count = Count;

fn old(logits: &[f32], top: usize) -> (Vec<usize>, Vec<f32>) {
    let mut ids: Vec<_> = (0..logits.len()).collect();
    ids.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    ids.truncate(top);
    let max = logits[ids[0]];
    let mut weights: Vec<_> = ids.iter().map(|&i| (logits[i] - max).exp()).collect();
    let total: f32 = weights.iter().sum();
    weights.iter_mut().for_each(|w| *w /= total);
    (ids, weights)
}

#[test]
fn expert_route_needs_only_its_returned_vectors() {
    let logits: Vec<_> = (0..4096).map(|i| ((i * 283) % 997) as f32 - 500.).collect();
    let expected = old(&logits, 64);
    assert_eq!(route(&logits, 64).unwrap(), expected);
    COUNT.with(|c| c.set(Some(0)));
    let actual = route(&logits, 64).unwrap();
    let requests = COUNT.with(|c| c.replace(None).unwrap());
    assert_eq!(actual, expected);
    eprintln!("route allocations={requests}");
    assert_eq!(requests, 2);
}

#[test]
fn ordered_scores_and_ties_remain_exact() {
    let values = [-1000., -1., -0., 0., 1., 1000.];
    for i in 0..values.len().pow(4) {
        let mut n = i;
        let logits: Vec<_> = (0..4)
            .map(|_| {
                let x = values[n % values.len()];
                n /= values.len();
                x
            })
            .collect();
        for top in 1..=4 {
            assert_eq!(route(&logits, top).unwrap(), old(&logits, top));
        }
    }
    for logits in [&[f32::NAN][..], &[f32::INFINITY], &[]] {
        assert!(route(logits, 1).is_err());
    }
    assert!(route(&[1.], 0).is_err());
    assert!(route(&[1.], 2).is_err());
}
