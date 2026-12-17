//! Stands in for the Metal device on systems without Metal. There is never one of these, so nothing here
//! can run.

use crate::device::{BufferId, Device};
use crate::error::{Error, Result};
use crate::lower::LoopNest;

pub enum MetalDevice {}

impl MetalDevice {
    pub fn new(_exact: bool) -> Result<MetalDevice> {
        Err(Error::Runtime("no GPU was found; use CPU".into()))
    }

    pub fn check_process() -> Result<()> {
        Ok(())
    }

    pub fn pause(&self) -> impl Sized + '_ {
        match *self {}
    }
}

impl Device for MetalDevice {
    type Executable = ();

    fn alloc(&self, _: usize) -> Result<BufferId> {
        match *self {}
    }

    fn free(&self, _: BufferId) {
        match *self {}
    }

    fn write(&self, _: BufferId, _: &[u8]) -> Result<()> {
        match *self {}
    }

    fn read(&self, _: BufferId, _: &mut [u8]) -> Result<()> {
        match *self {}
    }

    fn source(&self, _: &[LoopNest]) -> String {
        match *self {}
    }

    fn compile(&self, _: &[LoopNest]) -> Result<()> {
        match *self {}
    }

    fn run(&self, _: &(), _: &[BufferId]) -> Result<()> {
        match *self {}
    }
}
