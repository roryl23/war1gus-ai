checkpoint_digest(path) = bytes2hex(open(sha256, path))

# Keep the extracted installation read-only. The model and checkpoint are
# external to the runtime; don't copy an installed AI bundle or its run history.
function overlay_runtime(source, directory)
 target = joinpath(directory, "data.War1gus")
 function copy_tree(relative)
  mkdir(joinpath(target, relative))
  for name in readdir(joinpath(source, relative); sort=false)
   path = joinpath(relative, name)
   path == joinpath("scripts", "ai", "war1gus") && continue
   src = joinpath(source, path)
   if !islink(src) && isdir(src) && path in ("scripts", joinpath("scripts", "ai"))
    copy_tree(path)
   else
    cp(src, joinpath(target, path); follow_symlinks=false)
   end
  end
 end
 copy_tree("")
 sync_runtime(ROOT, target)
 return target
end

# Share only the private asset tree. The launcher expects this exact XDG
# layout; writable state, generated maps and saves stay private to each game.
function with_runtime(f::Function, source)
 return mktempdir(; prefix="war1gus-rollout-") do home
  f(overlay_runtime(source, mkpath(joinpath(home, "stratagus"))))
 end
end

function child_environment(overrides::AbstractDict{String,String})::Dict{String,String}
 environment = Dict{String,String}(ENV)
 delete!(environment, "LD_LIBRARY_PATH")
 delete!(environment, "LD_PRELOAD")
 merge!(environment, overrides)
 return environment
end

"""Run a launcher in a private Linux process group and reap it on every exit path."""
function run_match_process(command, environment, child_log, timeout_seconds::Int; error_log=child_log)
 spawned = run(pipeline(detach(setenv(command, child_environment(environment))),
   stdout=child_log, stderr=error_log); wait=false)
 leader = spawned isa Base.Process ? spawned : first(spawned.processes)
 group_id = getpid(leader)
 timed_out = false
 try
  timed_out = timedwait(() -> !process_running(leader), timeout_seconds; pollint=0.1) == :timed_out
 finally
  # The server may outlive its launcher. Keep the group ID even if the leader exited.
  result = ccall(:kill, Cint, (Cint, Cint), -group_id, Base.SIGKILL)
  kill_errno = result == 0 ? 0 : Base.Libc.errno()
  wait(spawned)
  (result == 0 || kill_errno == Base.Libc.ESRCH) ||
   throw(SystemError("kill launcher process group $group_id", kill_errno))
 end
 status = iszero(leader.termsignal) ? leader.exitcode : -leader.termsignal
 return timed_out, status
end

function sync_runtime(source_dir, data_dir)
 script = joinpath(source_dir, "cmake", "sync-runtime.cmake")
 isfile(script) || throw(ArgumentError("runtime sync script is missing: $script"))
 run(addenv(`cmake -DWAR1GUS_SOURCE_DIR=$source_dir -DWAR1GUS_DATA_DIR=$data_dir -P $script`,
  "LD_LIBRARY_PATH" => nothing))
end
