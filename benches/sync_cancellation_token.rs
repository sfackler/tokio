//! Models an HTTP server in which every connection task polls a shared
//! `CancellationToken::cancelled()` future each time it is polled, as a
//! graceful shutdown wrapper around each connection does.
//!
//! There is no real I/O. Each simulated connection is a closed-loop keep-alive
//! client: it waits for a request to arrive (a wakeup), spends some CPU time
//! reading it, awaits a batched operation that a background task completes
//! every few hundred microseconds, spends some CPU time writing the response,
//! and repeats. Each connection task is woken, and so polls the token's
//! future, twice per request.
//!
//! The per-request CPU time is much less than a real server spends on parsing,
//! TLS and so on. This lets a machine with a modest number of cores poll the
//! token often enough to saturate it. A server with more cores reaches the
//! same point with more realistic per-request costs.
//!
//! The variants differ only in how the connection wrapper treats the token:
//!
//! * `no_token`: the wrapper never polls the token, which gives the ceiling.
//! * `poll_every_time`: the wrapper polls `token.cancelled()` on every poll.
//! * `poll_on_waker_change`: the wrapper polls `token.cancelled()` only on its
//!   first poll, when the task's waker changes, and once a separate flag says
//!   that shutdown has started.

use std::future::{poll_fn, Future};
use std::pin::pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::task::Waker;
use std::thread;
use std::time::{Duration, Instant};

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use tokio::runtime::Runtime;
use tokio::sync::{oneshot, Notify};
use tokio_util::sync::CancellationToken;

const CONNECTIONS: usize = 6144;
const REQUESTS_PER_CONNECTION: usize = 10;
/// CPU time spent reading a request, before the batched operation.
const REQUEST_WORK: Duration = Duration::from_micros(1);
/// CPU time spent writing a response, after the batched operation.
const RESPONSE_WORK: Duration = Duration::from_micros(1);
const BATCH_INTERVAL: Duration = Duration::from_micros(300);
const BATCH_SHARDS: usize = 16;

#[derive(Clone, Copy)]
enum Mode {
    NoToken,
    PollEveryTime,
    PollOnWakerChange,
}

fn spin(duration: Duration) {
    let start = Instant::now();
    while start.elapsed() < duration {
        std::hint::spin_loop();
    }
}

/// Completes submitted operations in batches, every `BATCH_INTERVAL`.
struct Batcher {
    shards: Vec<Shard>,
}

struct Shard {
    pending: Mutex<Vec<oneshot::Sender<()>>>,
    tick: Notify,
}

impl Batcher {
    fn start(rt: &Runtime) -> Arc<Batcher> {
        let batcher = Arc::new(Batcher {
            shards: (0..BATCH_SHARDS)
                .map(|_| Shard {
                    pending: Mutex::new(vec![]),
                    tick: Notify::new(),
                })
                .collect(),
        });

        for i in 0..BATCH_SHARDS {
            let batcher = batcher.clone();
            rt.spawn(async move {
                let shard = &batcher.shards[i];
                loop {
                    shard.tick.notified().await;
                    let batch = std::mem::take(&mut *shard.pending.lock().unwrap());
                    for tx in batch {
                        let _ = tx.send(());
                    }
                }
            });
        }

        // Stops once the runtime and the server have been dropped.
        let weak = Arc::downgrade(&batcher);
        thread::spawn(move || {
            while let Some(batcher) = Weak::upgrade(&weak) {
                for shard in &batcher.shards {
                    shard.tick.notify_one();
                }
                drop(batcher);
                thread::sleep(BATCH_INTERVAL);
            }
        });

        batcher
    }

    async fn call(&self, key: usize) {
        let (tx, rx) = oneshot::channel();
        self.shards[key % BATCH_SHARDS]
            .pending
            .lock()
            .unwrap()
            .push(tx);
        rx.await.unwrap();
    }
}

struct Server {
    token: CancellationToken,
    shutting_down: AtomicBool,
    batcher: Arc<Batcher>,
}

/// Runs `future`, polling the shutdown token according to `mode`.
async fn with_graceful_shutdown<F: Future>(server: &Server, mode: Mode, future: F) -> F::Output {
    let mut future = pin!(future);
    let mut shutdown = pin!(server.token.cancelled());
    let mut shutdown_waker: Option<Waker> = None;

    poll_fn(|cx| {
        let poll_shutdown = match mode {
            Mode::NoToken => false,
            Mode::PollEveryTime => true,
            Mode::PollOnWakerChange => {
                server.shutting_down.load(Ordering::Acquire)
                    || !shutdown_waker
                        .as_ref()
                        .is_some_and(|w| w.will_wake(cx.waker()))
            }
        };
        if poll_shutdown {
            // The token is never cancelled in this benchmark.
            assert!(shutdown.as_mut().poll(cx).is_pending());
            if let Mode::PollOnWakerChange = mode {
                shutdown_waker = Some(cx.waker().clone());
            }
        }

        future.as_mut().poll(cx)
    })
    .await
}

async fn connection(server: Arc<Server>, mode: Mode, id: usize) {
    with_graceful_shutdown(&server, mode, async {
        for _ in 0..REQUESTS_PER_CONNECTION {
            // Wait for the next request to arrive.
            tokio::task::yield_now().await;
            spin(REQUEST_WORK);
            server.batcher.call(id).await;
            spin(RESPONSE_WORK);
        }
    })
    .await
}

fn bench_mode(c: &mut Criterion, name: &str, mode: Mode) {
    let rt = tokio::runtime::Builder::new_multi_thread().build().unwrap();
    let server = Arc::new(Server {
        token: CancellationToken::new(),
        shutting_down: AtomicBool::new(false),
        batcher: Batcher::start(&rt),
    });

    let mut group = c.benchmark_group("cancellation_token_server");
    group.throughput(Throughput::Elements(
        (CONNECTIONS * REQUESTS_PER_CONNECTION) as u64,
    ));
    group.sample_size(10);
    group.bench_function(name, |b| {
        b.iter(|| {
            rt.block_on(async {
                let connections = (0..CONNECTIONS)
                    .map(|id| tokio::spawn(connection(server.clone(), mode, id)))
                    .collect::<Vec<_>>();
                for connection in connections {
                    connection.await.unwrap();
                }
            })
        })
    });
    group.finish();
}

fn server(c: &mut Criterion) {
    bench_mode(c, "no_token", Mode::NoToken);
    bench_mode(c, "poll_every_time", Mode::PollEveryTime);
    bench_mode(c, "poll_on_waker_change", Mode::PollOnWakerChange);
}

criterion_group!(cancellation_token, server);
criterion_main!(cancellation_token);
