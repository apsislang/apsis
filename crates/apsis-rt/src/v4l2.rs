//! Linux V4L2 streaming capture with kernel-allocated `MMAP` DMA buffers.
//!
//! On Linux, a MIPI CSI-2 sensor behind a SoC receiver (Raspberry Pi Unicam/RP1-CFE, NVIDIA
//! Jetson VI, Rockchip ISP, i.MX8 MIPI-CSI) shows up as a V4L2 capture node. [`V4l2Camera`]
//! requests `MMAP` buffers, maps them into the process, and hands out each dequeued buffer as a
//! borrowed slice of the kernel's own DMA memory. Pixels are never copied. Dropping the
//! [`V4l2Frame`] re-queues the buffer to the driver.
//!
//! The ioctl ABI is declared locally against the C library `std` already links. No external
//! crates are used. On other operating systems `open` returns `ErrorKind::Unsupported`.

#[cfg(not(target_os = "linux"))]
use crate::dma::FrameMeta;
#[cfg(not(target_os = "linux"))]
use std::{io, path::Path, time::Duration};

/// Builds a V4L2 FourCC code.
pub const fn fourcc(code: &[u8; 4]) -> u32 {
    u32::from_le_bytes(*code)
}

pub const FOURCC_YUYV: u32 = fourcc(b"YUYV");
pub const FOURCC_GREY: u32 = fourcc(b"GREY");
/// 10-bit Bayer RGGB, MIPI-packed (RAW10).
pub const FOURCC_SRGGB10P: u32 = fourcc(b"pRAA");

#[cfg(target_os = "linux")]
mod sys {
    use std::os::raw::{c_int, c_long, c_ulong, c_void};

    #[cfg(target_env = "musl")]
    pub type IoctlReq = c_int;
    #[cfg(not(target_env = "musl"))]
    pub type IoctlReq = c_ulong;

    extern "C" {
        pub fn ioctl(fd: c_int, request: IoctlReq, ...) -> c_int;
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
        pub fn poll(fds: *mut PollFd, nfds: c_ulong, timeout: c_int) -> c_int;
    }

    #[repr(C)]
    pub struct PollFd {
        pub fd: c_int,
        pub events: i16,
        pub revents: i16,
    }

    pub const POLLIN: i16 = 0x1;
    pub const PROT_READ: c_int = 0x1;
    pub const PROT_WRITE: c_int = 0x2;
    pub const MAP_SHARED: c_int = 0x1;

    const IOC_WRITE: u32 = 1;
    const IOC_READ: u32 = 2;

    const fn ioc(dir: u32, nr: u32, size: usize) -> IoctlReq {
        (dir << 30 | (size as u32) << 16 | (b'V' as u32) << 8 | nr) as IoctlReq
    }

    pub const BUF_TYPE_VIDEO_CAPTURE: u32 = 1;
    pub const MEMORY_MMAP: u32 = 1;
    pub const FIELD_NONE: u32 = 1;
    pub const CAP_VIDEO_CAPTURE: u32 = 0x0000_0001;
    pub const CAP_STREAMING: u32 = 0x0400_0000;
    pub const CAP_DEVICE_CAPS: u32 = 0x8000_0000;
    pub const BUF_FLAG_ERROR: u32 = 0x0000_0040;

    #[repr(C)]
    pub struct Capability {
        pub driver: [u8; 16],
        pub card: [u8; 32],
        pub bus_info: [u8; 32],
        pub version: u32,
        pub capabilities: u32,
        pub device_caps: u32,
        pub reserved: [u32; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct PixFormat {
        pub width: u32,
        pub height: u32,
        pub pixelformat: u32,
        pub field: u32,
        pub bytesperline: u32,
        pub sizeimage: u32,
        pub colorspace: u32,
        pub priv_: u32,
        pub flags: u32,
        pub ycbcr_enc: u32,
        pub quantization: u32,
        pub xfer_func: u32,
    }

    #[repr(C)]
    pub union FmtUnion {
        pub pix: PixFormat,
        pub raw: [u8; 200],
        pub align: [usize; 200 / std::mem::size_of::<usize>()],
    }

    #[repr(C)]
    pub struct Format {
        pub type_: u32,
        pub fmt: FmtUnion,
    }

    #[repr(C)]
    pub struct RequestBuffers {
        pub count: u32,
        pub type_: u32,
        pub memory: u32,
        pub capabilities: u32,
        pub flags: u8,
        pub reserved: [u8; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Timeval {
        pub tv_sec: c_long,
        pub tv_usec: c_long,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Timecode {
        pub type_: u32,
        pub flags: u32,
        pub frames: u8,
        pub seconds: u8,
        pub minutes: u8,
        pub hours: u8,
        pub userbits: [u8; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub union BufM {
        pub offset: u32,
        pub userptr: c_ulong,
        pub planes: *mut c_void,
        pub fd: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Buffer {
        pub index: u32,
        pub type_: u32,
        pub bytesused: u32,
        pub flags: u32,
        pub field: u32,
        pub timestamp: Timeval,
        pub timecode: Timecode,
        pub sequence: u32,
        pub memory: u32,
        pub m: BufM,
        pub length: u32,
        pub reserved2: u32,
        pub request_fd: u32,
    }

    #[cfg(target_pointer_width = "64")]
    const _: () = {
        assert!(std::mem::size_of::<Capability>() == 104);
        assert!(std::mem::size_of::<Format>() == 208);
        assert!(std::mem::size_of::<RequestBuffers>() == 20);
        assert!(std::mem::size_of::<Buffer>() == 88);
    };

    pub const VIDIOC_QUERYCAP: IoctlReq = ioc(IOC_READ, 0, std::mem::size_of::<Capability>());
    pub const VIDIOC_S_FMT: IoctlReq = ioc(IOC_READ | IOC_WRITE, 5, std::mem::size_of::<Format>());
    pub const VIDIOC_REQBUFS: IoctlReq = ioc(
        IOC_READ | IOC_WRITE,
        8,
        std::mem::size_of::<RequestBuffers>(),
    );
    pub const VIDIOC_QUERYBUF: IoctlReq =
        ioc(IOC_READ | IOC_WRITE, 9, std::mem::size_of::<Buffer>());
    pub const VIDIOC_QBUF: IoctlReq = ioc(IOC_READ | IOC_WRITE, 15, std::mem::size_of::<Buffer>());
    pub const VIDIOC_DQBUF: IoctlReq = ioc(IOC_READ | IOC_WRITE, 17, std::mem::size_of::<Buffer>());
    pub const VIDIOC_STREAMON: IoctlReq = ioc(IOC_WRITE, 18, std::mem::size_of::<c_int>());
    pub const VIDIOC_STREAMOFF: IoctlReq = ioc(IOC_WRITE, 19, std::mem::size_of::<c_int>());

    #[cfg(all(test, target_pointer_width = "64"))]
    #[test]
    fn ioctl_numbers_match_linux_headers() {
        assert_eq!(VIDIOC_QUERYCAP, 0x8068_5600u32 as IoctlReq);
        assert_eq!(VIDIOC_S_FMT, 0xC0D0_5605u32 as IoctlReq);
        assert_eq!(VIDIOC_REQBUFS, 0xC014_5608u32 as IoctlReq);
        assert_eq!(VIDIOC_QUERYBUF, 0xC058_5609u32 as IoctlReq);
        assert_eq!(VIDIOC_QBUF, 0xC058_560Fu32 as IoctlReq);
        assert_eq!(VIDIOC_DQBUF, 0xC058_5611u32 as IoctlReq);
        assert_eq!(VIDIOC_STREAMON, 0x4004_5612u32 as IoctlReq);
    }
}

/// Negotiated capture format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct V4l2Format {
    pub width: u32,
    pub height: u32,
    pub fourcc: u32,
    pub bytes_per_line: u32,
    pub size_image: u32,
}

#[cfg(target_os = "linux")]
mod imp {
    use super::sys::*;
    use super::V4l2Format;
    use crate::dma::FrameMeta;
    use std::fs::{File, OpenOptions};
    use std::io;
    use std::os::fd::AsRawFd;
    use std::os::raw::{c_int, c_void};
    use std::path::Path;
    use std::time::Duration;

    fn xioctl<T>(fd: c_int, req: IoctlReq, arg: &mut T) -> io::Result<()> {
        loop {
            // SAFETY: `arg` points to a correctly sized `#[repr(C)]` struct for `req`.
            let r = unsafe { ioctl(fd, req, arg as *mut T as *mut c_void) };
            if r != -1 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.kind() != io::ErrorKind::Interrupted {
                return Err(err);
            }
        }
    }

    struct Mapping {
        ptr: *mut u8,
        len: usize,
    }

    pub struct V4l2Camera {
        file: File,
        maps: Vec<Mapping>,
        format: V4l2Format,
        driver: String,
        streaming: bool,
    }

    // SAFETY: mappings are only touched through `&mut self` or a lease borrowed from it.
    unsafe impl Send for V4l2Camera {}

    impl V4l2Camera {
        pub fn open(
            path: &Path,
            width: u32,
            height: u32,
            fourcc: u32,
            buffers: u32,
        ) -> io::Result<Self> {
            let file = OpenOptions::new().read(true).write(true).open(path)?;
            let fd = file.as_raw_fd();

            // SAFETY: all-zero is a valid bit pattern for these plain C structs.
            let mut cap: Capability = unsafe { std::mem::zeroed() };
            xioctl(fd, VIDIOC_QUERYCAP, &mut cap)?;
            let caps = if cap.capabilities & CAP_DEVICE_CAPS != 0 {
                cap.device_caps
            } else {
                cap.capabilities
            };
            if caps & CAP_VIDEO_CAPTURE == 0 || caps & CAP_STREAMING == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "device is not a streaming single-planar V4L2 capture node",
                ));
            }
            let driver = String::from_utf8_lossy(&cap.driver)
                .trim_end_matches('\0')
                .to_string();

            // SAFETY: as above.
            let mut fmt: Format = unsafe { std::mem::zeroed() };
            fmt.type_ = BUF_TYPE_VIDEO_CAPTURE;
            fmt.fmt.pix = PixFormat {
                width,
                height,
                pixelformat: fourcc,
                field: FIELD_NONE,
                bytesperline: 0,
                sizeimage: 0,
                colorspace: 0,
                priv_: 0,
                flags: 0,
                ycbcr_enc: 0,
                quantization: 0,
                xfer_func: 0,
            };
            xioctl(fd, VIDIOC_S_FMT, &mut fmt)?;
            // SAFETY: the driver filled the `pix` member for a VIDEO_CAPTURE format.
            let pix = unsafe { fmt.fmt.pix };
            let format = V4l2Format {
                width: pix.width,
                height: pix.height,
                fourcc: pix.pixelformat,
                bytes_per_line: pix.bytesperline,
                size_image: pix.sizeimage,
            };

            let mut req = RequestBuffers {
                count: buffers.max(2),
                type_: BUF_TYPE_VIDEO_CAPTURE,
                memory: MEMORY_MMAP,
                capabilities: 0,
                flags: 0,
                reserved: [0; 3],
            };
            xioctl(fd, VIDIOC_REQBUFS, &mut req)?;
            if req.count < 2 {
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    "driver granted fewer than 2 MMAP buffers",
                ));
            }

            let mut cam = Self {
                file,
                maps: Vec::with_capacity(req.count as usize),
                format,
                driver,
                streaming: false,
            };
            for index in 0..req.count {
                let mut buf = Self::blank_buffer(index);
                xioctl(fd, VIDIOC_QUERYBUF, &mut buf)?;
                // SAFETY: MMAP buffers report their mmap offset in `m.offset`.
                let offset = unsafe { buf.m.offset } as i64;
                // SAFETY: mapping a driver-provided buffer of `length` bytes at `offset`.
                let ptr = unsafe {
                    mmap(
                        std::ptr::null_mut(),
                        buf.length as usize,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED,
                        fd,
                        offset,
                    )
                };
                if ptr as isize == -1 {
                    return Err(io::Error::last_os_error());
                }
                cam.maps.push(Mapping {
                    ptr: ptr as *mut u8,
                    len: buf.length as usize,
                });
                xioctl(fd, VIDIOC_QBUF, &mut buf)?;
            }
            Ok(cam)
        }

        fn blank_buffer(index: u32) -> Buffer {
            // SAFETY: all-zero is valid for `Buffer`.
            let mut b: Buffer = unsafe { std::mem::zeroed() };
            b.index = index;
            b.type_ = BUF_TYPE_VIDEO_CAPTURE;
            b.memory = MEMORY_MMAP;
            b
        }

        pub fn format(&self) -> V4l2Format {
            self.format
        }

        pub fn driver(&self) -> &str {
            &self.driver
        }

        pub fn buffer_count(&self) -> usize {
            self.maps.len()
        }

        pub fn start(&mut self) -> io::Result<()> {
            if !self.streaming {
                let mut ty = BUF_TYPE_VIDEO_CAPTURE as c_int;
                xioctl(self.file.as_raw_fd(), VIDIOC_STREAMON, &mut ty)?;
                self.streaming = true;
            }
            Ok(())
        }

        pub fn stop(&mut self) -> io::Result<()> {
            if self.streaming {
                let mut ty = BUF_TYPE_VIDEO_CAPTURE as c_int;
                xioctl(self.file.as_raw_fd(), VIDIOC_STREAMOFF, &mut ty)?;
                self.streaming = false;
            }
            Ok(())
        }

        pub fn dequeue(&mut self, timeout: Duration) -> io::Result<Option<V4l2Frame<'_>>> {
            self.start()?;
            let fd = self.file.as_raw_fd();
            let mut pfd = PollFd {
                fd,
                events: POLLIN,
                revents: 0,
            };
            let ms = timeout.as_millis().min(i32::MAX as u128) as c_int;
            // SAFETY: one valid pollfd.
            let r = unsafe { poll(&mut pfd, 1, ms) };
            if r < 0 {
                return Err(io::Error::last_os_error());
            }
            if r == 0 {
                return Ok(None);
            }
            let mut buf = Self::blank_buffer(0);
            xioctl(fd, VIDIOC_DQBUF, &mut buf)?;
            let map = &self.maps[buf.index as usize];
            let len = (buf.bytesused as usize).min(map.len);
            // SAFETY: the driver hands the dequeued buffer to user space until it is re-queued.
            let data = unsafe { std::slice::from_raw_parts(map.ptr, len) };
            let ts_ns =
                buf.timestamp.tv_sec as u64 * 1_000_000_000 + buf.timestamp.tv_usec as u64 * 1_000;
            let bad = buf.flags & BUF_FLAG_ERROR != 0;
            let meta = FrameMeta {
                seq: buf.sequence as u64,
                timestamp_ns: ts_ns,
                len: len as u32,
                width: self.format.width,
                height: self.format.height,
                format: self.format.fourcc,
                units_ok: if bad { 0 } else { 1 },
                units_expected: 1,
                corrected: 0,
                errors: bad as u32,
            };
            Ok(Some(V4l2Frame {
                fd,
                buf,
                data,
                meta,
            }))
        }
    }

    impl Drop for V4l2Camera {
        fn drop(&mut self) {
            let _ = self.stop();
            for m in &self.maps {
                // SAFETY: unmapping exactly what `mmap` returned.
                unsafe { munmap(m.ptr as *mut c_void, m.len) };
            }
        }
    }

    pub struct V4l2Frame<'a> {
        fd: c_int,
        buf: Buffer,
        data: &'a [u8],
        meta: FrameMeta,
    }

    impl V4l2Frame<'_> {
        pub fn data(&self) -> &[u8] {
            self.data
        }
        pub fn meta(&self) -> &FrameMeta {
            &self.meta
        }
        pub fn addr(&self) -> usize {
            self.data.as_ptr() as usize
        }
    }

    impl Drop for V4l2Frame<'_> {
        fn drop(&mut self) {
            let mut buf = self.buf;
            let _ = xioctl(self.fd, VIDIOC_QBUF, &mut buf);
        }
    }
}

#[cfg(target_os = "linux")]
pub use imp::{V4l2Camera, V4l2Frame};

/// Stub on non-Linux hosts: V4L2 does not exist there.
#[cfg(not(target_os = "linux"))]
pub struct V4l2Camera {
    _private: (),
}

#[cfg(not(target_os = "linux"))]
pub struct V4l2Frame<'a> {
    data: &'a [u8],
    meta: FrameMeta,
}

#[cfg(not(target_os = "linux"))]
impl V4l2Frame<'_> {
    pub fn data(&self) -> &[u8] {
        self.data
    }
    pub fn meta(&self) -> &FrameMeta {
        &self.meta
    }
    pub fn addr(&self) -> usize {
        self.data.as_ptr() as usize
    }
}

#[cfg(not(target_os = "linux"))]
impl V4l2Camera {
    pub fn open(
        _path: &Path,
        _width: u32,
        _height: u32,
        _fourcc: u32,
        _buffers: u32,
    ) -> io::Result<Self> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "V4L2 capture is only available on Linux",
        ))
    }
    pub fn format(&self) -> V4l2Format {
        unreachable!("V4l2Camera cannot be constructed on this OS")
    }
    pub fn driver(&self) -> &str {
        ""
    }
    pub fn buffer_count(&self) -> usize {
        0
    }
    pub fn start(&mut self) -> io::Result<()> {
        Ok(())
    }
    pub fn stop(&mut self) -> io::Result<()> {
        Ok(())
    }
    pub fn dequeue(&mut self, _timeout: Duration) -> io::Result<Option<V4l2Frame<'_>>> {
        Ok(None)
    }
}
