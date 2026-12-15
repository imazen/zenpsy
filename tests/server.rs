use std::{
    io::{BufRead, BufReader, BufWriter, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

pub struct Server {
    address: SocketAddr,
    calls: Arc<AtomicUsize>,
    sent: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}
impl Server {
    pub fn new(data: Vec<u8>, ranges: bool, latency_ms: u64) -> Self {
        let socket = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        let mut server = Self {
            address: socket.local_addr().unwrap(),
            calls: Arc::default(),
            sent: Arc::default(),
            stop: Arc::default(),
            worker: None,
        };
        let (calls, sent, stop) = (
            server.calls.clone(),
            server.sent.clone(),
            server.stop.clone(),
        );
        server.worker = Some(thread::spawn(move || {
            thread::scope(|scope| {
                for stream in socket.incoming() {
                    let mut stream = stream.unwrap();
                    if stop.load(SeqCst) {
                        break;
                    }
                    let (data, calls, sent) = (&data, &calls, &sent);
                    scope.spawn(move||{
                        let mut lines=BufReader::new(&stream).lines();
                        // A TCP connection can close without sending an HTTP request.
                        let Some(request)=lines.next() else {return};
                        let request=request.unwrap();
                        if !request.starts_with("GET /test.imijset ") {
                            let _=stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
                            return
                        }
                        let mut requested=None;
                        for line in lines{
                            let line=line.unwrap().to_ascii_lowercase();
                            if line.is_empty(){break}
                            if let Some(span)=line.strip_prefix("range: bytes="){
                                let (a,b)=span.split_once('-').unwrap();
                                requested=Some(a.parse::<usize>().unwrap()..b.parse::<usize>().unwrap()+1);
                            }
                        }
                        calls.fetch_add(1,SeqCst);
                        thread::sleep(Duration::from_millis(latency_ms));
                        let (status,headers,body)=if ranges {
                            let r=requested.unwrap();
                            ("206 Partial Content",format!("Accept-Ranges: bytes\r\nContent-Range: bytes {}-{}/{}",r.start,r.end-1,data.len()),&data[r])
                        } else {
                            ("200 OK","Accept-Ranges: none".into(),data.as_slice())
                        };
                        sent.fetch_add(body.len(),SeqCst);
                        // Send small range replies in one write. Fragmented headers can
                        // add a TCP delayed ACK to the latency we inject above.
                        let mut stream = BufWriter::new(stream);
                        write!(stream,"HTTP/1.1 {status}\r\n{headers}\r\nETag: \"fixture\"\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",body.len()).unwrap();
                        // A sequential probe may close before consuming the whole body.
                        let _ = stream.write_all(body).and_then(|()| stream.flush());
                    });
                }
            })
        }));
        server
    }
    pub fn url(&self) -> String {
        format!("http://{}/test.imijset", self.address)
    }
    pub fn stats(&self) -> (usize, usize) {
        (self.calls.load(SeqCst), self.sent.load(SeqCst))
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, SeqCst);
        let _ = TcpStream::connect(self.address);
        let joined = self.worker.take().unwrap().join();
        if !thread::panicking() {
            joined.unwrap()
        }
    }
}
