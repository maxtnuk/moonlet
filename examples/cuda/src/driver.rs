//! The part of the CUDA driver API that a device needs. All `unsafe` code is here.
//!
//! `libcuda.so.1` comes with the driver of the GPU and is opened when the program runs, so it builds without the CUDA toolkit and also
//! where there is no GPU. The signatures are those of `cuda.h`.

use libloading::Library;
use std::cell::{Cell, RefCell};
use std::ffi::{c_char, c_int, c_uchar, c_uint, c_void, CStr, CString};
use thiserror::Error;

/// Why the GPU cannot be used, or did not do what it was asked to.
#[derive(Debug, Error)]
pub enum DriverError {
    #[error("no NVIDIA driver: {0}")]
    NoLibrary(libloading::Error),
    #[error("the NVIDIA driver is older than that of CUDA 12.4: {0}")]
    NoFunction(libloading::Error),
    #[error("the GPU has no room for {0} more bytes")]
    Full(usize),
    #[error("{function}: {text}")]
    Failed { function: &'static str, text: String },
    #[error("{0} is not a name of a kernel")]
    Name(String),
    #[error("{} bytes at {at} are not inside of a buffer of {size}", .len)]
    Outside { at: usize, len: usize, size: usize },
}

type Status = c_int;
type Pointer = u64;
type Handle = *mut c_void;

const OUT_OF_MEMORY: Status = 2; // CUDA_ERROR_OUT_OF_MEMORY
const DEVICE: c_int = 2; // CU_MEMORYTYPE_DEVICE
const MAX_PITCH: c_int = 11; // CU_DEVICE_ATTRIBUTE_MAX_PITCH
const MAX_SHARED: c_int = 97; // CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
const MAJOR: c_int = 75; // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
const SET_SHARED: c_int = 8; // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
/// More dynamic shared memory than this has to be asked for.
const PLAIN_SHARED: u32 = 48 << 10;

/// `CUDA_MEMCPY2D`.
#[repr(C)]
struct Copy2d {
    src_x: usize,
    src_y: usize,
    src_type: c_int,
    src_host: *const c_void,
    src: Pointer,
    src_array: Handle,
    src_pitch: usize,
    dst_x: usize,
    dst_y: usize,
    dst_type: c_int,
    dst_host: *mut c_void,
    dst: Pointer,
    dst_array: Handle,
    dst_pitch: usize,
    width: usize,
    height: usize,
}

macro_rules! functions {
    ($($name:ident = $symbol:literal ($($arg:ty),*);)*) => {
        #[allow(non_snake_case)]
        struct Functions { $($name: unsafe extern "C" fn($($arg),*) -> Status,)* }

        impl Functions {
            fn new(library: &Library) -> Result<Functions, libloading::Error> {
                // SAFETY: the types are those of `cuda.h`, and `Gpu` keeps the library open as long as the functions
                unsafe { Ok(Functions { $($name: *library.get(concat!($symbol, "\0").as_bytes())?,)* }) }
            }
        }
    };
}

functions! {
    init = "cuInit"(c_uint);
    device = "cuDeviceGet"(*mut c_int, c_int);
    attribute = "cuDeviceGetAttribute"(*mut c_int, c_int, c_int);
    retain = "cuDevicePrimaryCtxRetain"(*mut Handle, c_int);
    release = "cuDevicePrimaryCtxRelease_v2"(c_int);
    set_current = "cuCtxSetCurrent"(Handle);
    stream = "cuStreamCreate"(*mut Handle, c_uint);
    destroy = "cuStreamDestroy_v2"(Handle);
    synchronize = "cuStreamSynchronize"(Handle);
    alloc = "cuMemAlloc_v2"(*mut Pointer, usize);
    free = "cuMemFree_v2"(Pointer);
    to_device = "cuMemcpyHtoDAsync_v2"(Pointer, *const c_void, usize, Handle);
    to_host = "cuMemcpyDtoHAsync_v2"(*mut c_void, Pointer, usize, Handle);
    copy = "cuMemcpyDtoDAsync_v2"(Pointer, Pointer, usize, Handle);
    fill = "cuMemsetD8Async"(Pointer, c_uchar, usize, Handle);
    fill_2d = "cuMemsetD2D8Async"(Pointer, usize, c_uchar, usize, usize, Handle);
    copy_2d = "cuMemcpy2DAsync_v2"(*const Copy2d, Handle);
    load = "cuModuleLoadData"(*mut Handle, *const c_void);
    unload = "cuModuleUnload"(Handle);
    function = "cuModuleGetFunction"(*mut Handle, Handle, *const c_char);
    param = "cuFuncGetParamInfo"(Handle, usize, *mut usize, *mut usize);
    set_attribute = "cuFuncSetAttribute"(Handle, c_int, c_int);
    launch = "cuLaunchKernel"(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void, *mut *mut c_void);
    error_text = "cuGetErrorString"(Status, *mut *const c_char);
}

/// The first GPU, with one stream: what is asked of it happens in that order, but later.
pub struct Gpu {
    f: Functions,
    device: c_int,
    context: Handle,
    stream: Handle,
    max_pitch: usize,
    /// Bytes of host memory that the GPU may still be reading.
    sent: RefCell<Vec<Vec<u8>>>,
    allocated: Cell<usize>,
    // the functions above are in here, so it is the last to go
    _library: Library,
}

/// Memory of the GPU.
pub struct Block {
    at: Pointer,
    size: usize,
}

/// A compiled function.
pub struct Kernel {
    module: Handle,
    function: Handle,
    shared: u32,
    /// How many arguments it has.
    args: usize,
}

/// An argument of a kernel.
#[derive(Debug, Clone, Copy)]
pub enum Arg<'a> {
    /// The address of a byte of a block.
    At(&'a Block, usize),
    Null,
    I32(i32),
    I64(i64),
    F32(f32),
}

impl std::fmt::Debug for Block {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{} bytes", self.size)
    }
}

impl Block {
    pub fn size(&self) -> usize {
        self.size
    }

    /// The address of some bytes.
    fn bytes(&self, at: usize, len: usize) -> Result<Pointer, DriverError> {
        if at.checked_add(len).is_none_or(|end| end > self.size) {
            return Err(DriverError::Outside { at, len, size: self.size });
        }
        Ok(self.at + at as u64)
    }
}

impl Gpu {
    pub fn new() -> Result<Gpu, DriverError> {
        // SAFETY: loading the library of the driver runs nothing that has a condition
        let library = unsafe { Library::new("libcuda.so.1") }.map_err(DriverError::NoLibrary)?;
        let f = Functions::new(&library).map_err(DriverError::NoFunction)?;
        let mut gpu = Gpu { f, device: 0, context: std::ptr::null_mut(), stream: std::ptr::null_mut(), max_pitch: 0, sent: RefCell::default(), allocated: Cell::new(0), _library: library };
        // SAFETY: every pointer is to a variable of the right type that lives longer than the call. If one fails, `drop` undoes the others
        unsafe {
            gpu.check("cuInit", (gpu.f.init)(0))?;
            let mut device = 0;
            gpu.check("cuDeviceGet", (gpu.f.device)(&mut device, 0))?;
            gpu.device = device;
            let mut context = std::ptr::null_mut();
            gpu.check("cuDevicePrimaryCtxRetain", (gpu.f.retain)(&mut context, gpu.device))?;
            gpu.context = context;
            gpu.bind()?;
            let mut stream = std::ptr::null_mut();
            gpu.check("cuStreamCreate", (gpu.f.stream)(&mut stream, 0))?;
            gpu.stream = stream;
        }
        gpu.max_pitch = gpu.attribute(MAX_PITCH)? as usize;
        Ok(gpu)
    }

    fn attribute(&self, which: c_int) -> Result<c_int, DriverError> {
        let mut value = 0;
        // SAFETY: `value` lives longer than the call
        self.check("cuDeviceGetAttribute", unsafe { (self.f.attribute)(&mut value, which, self.device) })?;
        Ok(value)
    }

    /// The first digit of the compute capability. Compiled kernels run only on the same one.
    pub fn major(&self) -> Result<u32, DriverError> {
        Ok(self.attribute(MAJOR)? as u32)
    }

    fn check(&self, function: &'static str, status: Status) -> Result<(), DriverError> {
        if status == 0 {
            return Ok(());
        }
        let mut text = std::ptr::null();
        // SAFETY: the driver gives a pointer to a text that it never changes, or an error
        let known = unsafe { (self.f.error_text)(status, &mut text) == 0 && !text.is_null() };
        // SAFETY: see above; the text ends with a 0
        let text = if known { unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned() } else { "unknown error".to_string() };
        Err(DriverError::Failed { function, text: format!("{text} ({status})") })
    }

    /// The context belongs to a thread, so every call that needs it does this first.
    fn bind(&self) -> Result<(), DriverError> {
        // SAFETY: the context is alive as long as `self`
        self.check("cuCtxSetCurrent", unsafe { (self.f.set_current)(self.context) })
    }

    /// How many bytes are allocated now.
    pub fn allocated(&self) -> usize {
        self.allocated.get()
    }

    /// New memory. It has to go back with [`Gpu::free`].
    pub fn alloc(&self, size: usize) -> Result<Block, DriverError> {
        self.bind()?;
        let mut at = 0;
        // SAFETY: `at` lives longer than the call
        let status = unsafe { (self.f.alloc)(&mut at, size) };
        if status == OUT_OF_MEMORY {
            return Err(DriverError::Full(size));
        }
        self.check("cuMemAlloc", status)?;
        self.allocated.set(self.allocated.get() + size);
        Ok(Block { at, size })
    }

    /// Gives memory back, after everything that could use it.
    pub fn free(&self, block: Block) -> Result<(), DriverError> {
        self.wait()?;
        // SAFETY: the block is from `alloc`, is given away here, and the stream is done with it
        self.check("cuMemFree", unsafe { (self.f.free)(block.at) })?;
        self.allocated.set(self.allocated.get() - block.size);
        Ok(())
    }

    /// Waits until all is done. An error of a kernel that ran before is found here.
    pub fn wait(&self) -> Result<(), DriverError> {
        self.bind()?;
        // SAFETY: the stream is alive as long as `self`
        self.check("cuStreamSynchronize", unsafe { (self.f.synchronize)(self.stream) })?;
        self.sent.borrow_mut().clear();
        Ok(())
    }

    /// Copies from the host.
    pub fn write(&self, to: &Block, at: usize, bytes: Vec<u8>) -> Result<(), DriverError> {
        let y = to.bytes(at, bytes.len())?;
        self.bind()?;
        // SAFETY: `to` has room for the bytes. The driver may read them after the call, so they are kept until the stream is done
        let done = unsafe { (self.f.to_device)(y, bytes.as_ptr().cast(), bytes.len(), self.stream) };
        self.sent.borrow_mut().push(bytes);
        self.check("cuMemcpyHtoDAsync", done)?;
        if self.sent.borrow().iter().map(Vec::len).sum::<usize>() > 64 << 20 {
            self.wait()?;
        }
        Ok(())
    }

    /// Copies to the host, and waits for that.
    pub fn read(&self, from: &Block, at: usize, len: usize) -> Result<Vec<u8>, DriverError> {
        let x = from.bytes(at, len)?;
        self.bind()?;
        let mut bytes = vec![0; len];
        // SAFETY: both sides have so many bytes, and `bytes` is not touched before `wait` is back
        let done = self.check("cuMemcpyDtoHAsync", unsafe { (self.f.to_host)(bytes.as_mut_ptr().cast(), x, len, self.stream) });
        let waited = self.wait();
        done.and(waited).map(|()| bytes)
    }

    /// Makes rows of `width` bytes 0; the next one starts `pitch` bytes further.
    pub fn clear(&self, to: &Block, at: usize, pitch: usize, width: usize, rows: usize) -> Result<(), DriverError> {
        if width == 0 || rows == 0 {
            return Ok(());
        }
        let dst = to.bytes(at, (rows - 1) * pitch + width)?;
        self.bind()?;
        // as in `copy`
        if pitch == width || rows == 1 || pitch > self.max_pitch || pitch < width {
            let (width, rows) = if pitch == width { (width * rows, 1) } else { (width, rows) };
            for k in 0..rows as u64 {
                // SAFETY: the last row is inside of the block
                self.check("cuMemsetD8Async", unsafe { (self.f.fill)(dst + k * pitch as u64, 0, width, self.stream) })?;
            }
            return Ok(());
        }
        // SAFETY: the last row is inside of the block
        self.check("cuMemsetD2D8Async", unsafe { (self.f.fill_2d)(dst, pitch, 0, width, rows, self.stream) })
    }

    /// Copies rows of `width` bytes; the next one starts so many bytes further.
    pub fn copy(&self, (from, x, x_pitch): (&Block, usize, usize), (to, y, y_pitch): (&Block, usize, usize), width: usize, rows: usize) -> Result<(), DriverError> {
        if width == 0 || rows == 0 {
            return Ok(());
        }
        let (src, dst) = (from.bytes(x, (rows - 1) * x_pitch + width)?, to.bytes(y, (rows - 1) * y_pitch + width)?);
        self.bind()?;
        // rows that are too far apart for one call are copied one by one, and so are those that follow each other: in one piece
        let near = x_pitch == width && y_pitch == width;
        if near || rows == 1 || x_pitch.max(y_pitch) > self.max_pitch || x_pitch.min(y_pitch) < width {
            let (width, rows) = if near { (width * rows, 1) } else { (width, rows) };
            for k in 0..rows as u64 {
                // SAFETY: the last row is inside of both blocks
                self.check("cuMemcpyDtoDAsync", unsafe { (self.f.copy)(dst + k * y_pitch as u64, src + k * x_pitch as u64, width, self.stream) })?;
            }
            return Ok(());
        }
        let null = std::ptr::null_mut();
        let all = Copy2d {
            src_x: 0,
            src_y: 0,
            src_type: DEVICE,
            src_host: null,
            src,
            src_array: null,
            src_pitch: x_pitch,
            dst_x: 0,
            dst_y: 0,
            dst_type: DEVICE,
            dst_host: null,
            dst,
            dst_array: null,
            dst_pitch: y_pitch,
            width,
            height: rows,
        };
        // SAFETY: the last row is inside of both blocks, and the driver has read `all` when it is back
        let done = unsafe { (self.f.copy_2d)(&all, self.stream) };
        self.check("cuMemcpy2DAsync", done)
    }

    /// Loads a function from a cubin or PTX. `sizes` are those of its arguments in bytes, which have to be right.
    pub fn load(&self, image: &[u8], name: &str, shared: u32, sizes: &[usize]) -> Result<Kernel, DriverError> {
        let entry = CString::new(name).map_err(|_| DriverError::Name(name.to_string()))?;
        // PTX is a text that has to end with a 0
        let image = [image, &[0]].concat();
        self.bind()?;
        let mut kernel = Kernel { module: std::ptr::null_mut(), function: std::ptr::null_mut(), shared, args: sizes.len() };
        // SAFETY: the image is whole and ends with a 0, and the driver has read it when it is back
        self.check("cuModuleLoadData", unsafe { (self.f.load)(&mut kernel.module, image.as_ptr().cast()) })?;
        let ready = self.prepare(&mut kernel, &entry, sizes);
        if let Err(e) = ready {
            self.unload(kernel);
            return Err(e);
        }
        Ok(kernel)
    }

    fn prepare(&self, kernel: &mut Kernel, entry: &CStr, sizes: &[usize]) -> Result<(), DriverError> {
        // SAFETY: the module was loaded, and the name ends with a 0
        self.check("cuModuleGetFunction", unsafe { (self.f.function)(&mut kernel.function, kernel.module, entry.as_ptr()) })?;
        let size = |k: usize| {
            let (mut offset, mut size) = (0, 0);
            // SAFETY: both variables live longer than the call. It is an error if there is no argument `k`
            (unsafe { (self.f.param)(kernel.function, k, &mut offset, &mut size) } == 0).then_some(size)
        };
        // `launch` relies on this: with too few arguments the driver would read behind the end
        let found: Vec<usize> = (0..=sizes.len()).map_while(size).collect();
        if found != sizes {
            let text = format!("{} has arguments of {found:?} bytes (or more of them), and its description says {sizes:?}", entry.to_string_lossy());
            return Err(DriverError::Failed { function: "cuFuncGetParamInfo", text });
        }
        if kernel.shared > PLAIN_SHARED {
            let most = self.attribute(MAX_SHARED)?;
            // SAFETY: the function is from the module above
            self.check("cuFuncSetAttribute", unsafe { (self.f.set_attribute)(kernel.function, SET_SHARED, most) })?;
        }
        Ok(())
    }

    pub fn unload(&self, kernel: Kernel) {
        // SAFETY: the kernel is given away here, and nothing of it runs any more. There is nobody to tell if this fails
        let _ = self.wait().map(|()| unsafe { (self.f.unload)(kernel.module) });
    }

    /// Starts a kernel and does not wait. What it reads and writes is up to the kernel and its arguments: the driver checks neither, so the
    /// files with kernels have to be as trustworthy as this program.
    pub fn launch(&self, kernel: &Kernel, grid: [u32; 3], block: [u32; 3], args: &[Arg]) -> Result<(), DriverError> {
        if args.len() != kernel.args {
            return Err(DriverError::Failed { function: "cuLaunchKernel", text: format!("{} arguments for a kernel with {}", args.len(), kernel.args) });
        }
        self.bind()?;
        // every value in a place of 8 bytes, of which the driver reads as many as the argument has
        let mut values: Vec<[u8; 8]> = args.iter().map(|a| a.bytes()).collect::<Result<_, _>>()?;
        let mut pointers: Vec<*mut c_void> = values.iter_mut().map(|v| v.as_mut_ptr().cast()).collect();
        let ([gx, gy, gz], [bx, by, bz]) = (grid, block);
        // SAFETY: there is one pointer for every argument, to as many bytes as it has: `load` compared them. They are read during the call
        let status = unsafe { (self.f.launch)(kernel.function, gx, gy, gz, bx, by, bz, kernel.shared, self.stream, pointers.as_mut_ptr(), std::ptr::null_mut()) };
        self.check("cuLaunchKernel", status)
    }
}

impl Arg<'_> {
    fn bytes(&self) -> Result<[u8; 8], DriverError> {
        let four = |x: [u8; 4]| [x[0], x[1], x[2], x[3], 0, 0, 0, 0];
        Ok(match *self {
            Arg::At(block, at) => block.bytes(at, 0)?.to_ne_bytes(),
            Arg::Null => [0; 8],
            Arg::I32(x) => four(x.to_ne_bytes()),
            Arg::I64(x) => x.to_ne_bytes(),
            Arg::F32(x) => four(x.to_ne_bytes()),
        })
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: only what was made is taken down, once, and after the stream is done. There is nobody to tell if this fails
        unsafe {
            if !self.stream.is_null() {
                let _ = self.wait();
                (self.f.destroy)(self.stream);
            }
            if !self.context.is_null() {
                (self.f.release)(self.device);
            }
        }
    }
}
