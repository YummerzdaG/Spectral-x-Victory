use super::*;

#[test]
fn repeated_gpu_writes_keep_their_first_copy_back_order() {
    let Some(host) = host() else { return };
    let mut title = [0u8; 3];
    let start = title.as_mut_ptr() as usize;
    let make_shadow = || {
        let len = title.len() as u64;
        let (buffer, data) = host.shared_buffer(len).unwrap();
        // These lists have no GPU commands. The deferred work below writes the mapped bytes.
        Arc::new(Shadow::new(buffer, data, 0, start as u64, len))
    };
    let a = make_shadow();
    let b = make_shadow();
    let first = host.new_list().unwrap();
    first.defer_refresh(&a, start, 3);
    first.defer_refresh(&b, start, 3);
    first.defer_gpu_write(&a, start, 2);
    first.defer_gpu_write(&a, start, 2);
    first.defer_gpu_write(&a, start, 1);
    first.close();

    let second = host.new_list().unwrap();
    second.defer_gpu_write(&b, start, 2);
    second.defer(start + 2, 1, move || {
        // SAFETY: the title array lives through both synchronous submissions.
        unsafe { (start as *mut u8).add(2).write(33) };
    });
    second.defer_refresh(&a, start + 2, 1);
    second.defer_gpu_write(&a, start, 2);
    second.defer_host(move || {
        assert_eq!(
            *a.pending.lock().unwrap(),
            [(start, start + 2), (start, start + 1)]
        );
        assert_eq!(*b.pending.lock().unwrap(), [(start, start + 2)]);
        // SAFETY: both shadows own three mapped bytes, used by this submitting thread.
        unsafe {
            assert_eq!(
                a.data.add(2).read(),
                33,
                "a duplicate must still flush refreshes"
            );
            a.data.write(a.data.read() + 11);
            b.data.write(b.data.read() + 22);
        }
    });
    second.close();

    for expected in [22, 44] {
        host.execute(&[&first, &second]);
        assert_eq!(
            title,
            [expected, 0, 33],
            "the second shadow writes back last"
        );
    }
}

/// `VICTORY_LATE_WAIT`: a submission sent ahead lands before a later one
/// reads what its shaders wrote (here a title copy of the range), and a
/// list sent again while it may still be in the air waits for it.
#[test]
fn results_of_a_submission_sent_ahead_reach_later_reads() {
    let Some(host) = host() else { return };
    let mut title = vec![0u8; 64];
    let mut copied = vec![0u8; 16];
    let start = title.as_mut_ptr() as usize;
    let dst = copied.as_mut_ptr() as usize;
    let (buffer, data) = host.shared_buffer(64).unwrap();
    let shadow = Arc::new(Shadow::new(buffer, data, 0, start as u64, 64));
    let data = data as usize;
    let first = Arc::new(host.new_list().unwrap());
    first.defer_refresh(&shadow, start, 64);
    first.defer_gpu_write(&shadow, start, 16);
    // Stands in for the shaders: the copy's bytes change after the range
    // was declared.
    first.defer_host(move || {
        // SAFETY: the shadow's 64 mapped bytes.
        unsafe { std::ptr::write_bytes(data as *mut u8, 7, 16) };
    });
    first.close();
    host.execute_late(vec![first.clone()], Vec::new());
    let second = Arc::new(host.new_list().unwrap());
    second.defer_copy(dst as *mut u8, start as *const u8, 16);
    second.close();
    host.execute_late(vec![second], Vec::new());
    host.execute_late(vec![first.clone()], Vec::new());
    // A synchronous submission lands everything before it.
    let sync = host.new_list().unwrap();
    sync.close();
    host.execute(&[&sync]);
    assert_eq!(copied, [7; 16], "the copy read the landed results");
    assert_eq!(title[..16], [7; 16]);
    assert_eq!(title[16..], [0; 48]);
}
