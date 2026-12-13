# What a Vulkan device offers mruby-gpu: the values behind the four optional
# features of GPU.info[:features], and what the runtime makes of them. The
# tables of docs/devices/README.md come from this script.
#
#   vulkaninfo > vulkaninfo.txt
#   mruby tools/vulkan_features.rb vulkaninfo.txt ["SYSTEM"]
#
# tools/vulkan_features.sh runs both, and gives SYSTEM, a short description of
# the system for the table. Run it on the device, from the gem's root, with an
# mruby built with mruby-gpu-runtime, this gem and mruby-io (the default
# gembox has mruby-io). It looks at the device the runtime chooses: set
# MRUBY_GPU_DEVICE to look at another one.
#
# The runtime says whether it has each feature, but not the values it decides
# that from, such as timestampValidBits or the subgroup operations. Those are
# read from vulkaninfo's text output (not --summary or --json). The script
# prints:
#
#  1. What the runtime reports: GPU.devices, GPU.info, GPU.memory[:heap_bytes],
#     and the clock that GPU.profile gives two dispatches, with timestamps and
#     with timestamps: false, which is the path of a device that has none.
#  2. From vulkaninfo, for the same device: its driver and Vulkan version, and
#     the values of the table, from the queue family the runtime uses (the
#     first with compute) and the heap it counts (that of the first memory
#     type that is host-visible and host-coherent).
#  3. Whether each answer of the runtime follows from those values by the
#     rules of gpu_init in mruby-gpu-runtime (src/gpu_vulkan.c). A line that
#     does not says DIFFERS.
#  4. The device's rows for the three tables of docs/devices/README.md.
#
# Without a file it prints part 1 only.

def size_text(bytes)
  return format("%.2f GiB", bytes / 1073741824.0) if bytes >= 1 << 30
  format("%.0f MiB", bytes / 1048576.0)
end

# "SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT" -> "shuffle_relative"
def flag_name(flag, prefix)
  flag.sub(prefix, "").sub("_BIT", "").downcase
end

def show(key, value)
  puts "  #{key.ljust(30)} #{value}"
end

# ---- 1. The runtime ----

def runtime_report
  info = GPU.info
  heap = GPU.memory[:heap_bytes]
  puts "What mruby-gpu-runtime reports"
  GPU.devices.each do |d|
    chosen = d[:index] == info[:device_index] ? " (in use)" : ""
    show("device #{d[:index]}", "#{d[:name]}, #{d[:type]}#{chosen}")
  end
  show("api_version", info[:api_version])
  info[:features].each { |k, v| show(k.to_s, v) }
  show("heap_bytes", "#{heap} (#{size_text(heap)})")

  # Two dispatches in one batch, run once first so that their pipelines exist.
  a = GPU::SFloat.new(1 << 16).seq
  work = lambda { (a * 2 + 1).head(4) }
  work.call
  clock = nil
  [true, false].each do |ts|
    prof = GPU.profile(timestamps: ts) { work.call }
    times = prof.dispatches.map { |d| format("%s %.1f us %s", d[:label], d[:time_us], d[:clock]) }
    show(ts ? "GPU.profile" : "GPU.profile(timestamps: false)", "clock #{prof.clock}: #{times.join(', ')}")
    next unless ts
    # The table's clock is the profile's, unless a dispatch fell back to the
    # CPU's because its timestamps could not be right.
    clock = prof.dispatches.all? { |d| d[:clock] == prof.clock } ? prof.clock.to_s : "#{prof.clock}, some dispatches cpu"
  end
  {info: info, heap: heap, clock: clock}
end

# ---- 2. vulkaninfo ----

# One Hash for each GPU of vulkaninfo's part "Device Properties and
# Extensions", in its order (GPU0, GPU1, ...).
def read_vulkaninfo(text)
  gpus = []
  lines = nil
  started = false
  text.split("\n").each do |line|
    if !started
      started = line.strip == "Device Properties and Extensions:"
    elsif line.start_with?("GPU") && line.end_with?(":") && line.size > 4 &&
          line[3...-1].bytes.all? { |b| b >= 48 && b <= 57 }
      lines = []
      gpus << lines
    elsif lines
      lines << line
    end
  end
  gpus.map { |l| read_gpu(l) }
end

def rule?(s)   # an underline, "-----" or "====="
  s.bytes.all? { |b| b == 45 || b == 61 }
end

#   :values      the first value of each "key = value" outside the blocks below
#   :ops         the subgroup operations, as written (SUBGROUP_FEATURE_BASIC_BIT)
#   :stages      the stages that have subgroup operations (SHADER_STAGE_COMPUTE_BIT)
#   :extensions  the device extensions' names
#   :queues      one Hash for each queue family, of its "key = value" lines
#   :heaps       one for each memory heap ("size", and "budget" with VK_EXT_memory_budget)
#   :types       one for each memory type ("heapIndex", and :flags)
def read_gpu(lines)
  g = {values: {}, ops: [], stages: [], extensions: [], queues: [], heaps: [], types: []}
  block = nil
  i = 0
  while i < lines.size
    line = lines[i]
    s = line.strip
    i += 1
    next if s.empty? || rule?(s)
    # A line that is not indented starts a section, and ends the block.
    block = nil unless line.start_with?("\t") || line.start_with?(" ")
    key = s.split(":")[0].split("=")[0].strip
    if key.start_with?("queueProperties[") || key.start_with?("VkQueueFamilyProperties[")
      g[:queues] << (block = {})
    elsif key.start_with?("memoryHeaps[")
      g[:heaps] << (block = {})
    elsif key.start_with?("memoryTypes[")
      g[:types] << (block = {flags: []})
    elsif key == "Device Extensions"
      n = s.split("count =")[1].to_i
      while n > 0 && i < lines.size
        e = lines[i].strip
        i += 1
        next if e.empty? || rule?(e)
        g[:extensions] << e.split(" ")[0]
        n -= 1
      end
    elsif %w[subgroupSupportedOperations supportedOperations subgroupSupportedStages supportedStages].include?(key)
      list = key.end_with?("Operations") ? :ops : :stages
      items = []
      if s.include?("count =")
        s.split("count =")[1].to_i.times do
          break if i >= lines.size
          items << lines[i].strip
          i += 1
        end
      else   # an older vulkaninfo: "supportedOperations = A | B"
        items = s.split("=", 2)[1].split("|").map { |x| x.strip }
      end
      g[list] = items if g[list].empty?
    elsif s.include?("=")
      k, v = s.split("=", 2).map { |x| x.strip }
      if block
        block[k] ||= v
        block[:flags].concat(v.split("|").map { |x| x.strip }) if k == "propertyFlags" && v.include?("MEMORY_PROPERTY_")
      else
        g[:values][k] ||= v
      end
    elsif block && block[:flags] && s.start_with?("MEMORY_PROPERTY_")
      block[:flags] << s
    end
  end
  g
end

# The values the table records, chosen as the runtime chooses them.
def table_values(g)
  v = g[:values]
  qi = g[:queues].index { |q| q["queueFlags"].to_s.include?("QUEUE_COMPUTE_BIT") }
  t = g[:types].find do |x|
    x[:flags].include?("MEMORY_PROPERTY_HOST_VISIBLE_BIT") && x[:flags].include?("MEMORY_PROPERTY_HOST_COHERENT_BIT")
  end
  hi = t ? t["heapIndex"].to_i : nil
  heap = hi ? g[:heaps][hi] : nil
  {
    name: v["deviceName"].to_s, type: v["deviceType"].to_s,
    driver: "#{v['driverName']} (#{v['driverInfo']})",
    api: v["apiVersion"].to_s.split(" ")[0].to_s,
    ts_both: v["timestampComputeAndGraphics"].to_s,
    period: v["timestampPeriod"].to_s,
    queue: qi, queues: g[:queues].size, queue_flags: qi ? g[:queues][qi]["queueFlags"] : nil,
    bits: qi ? g[:queues][qi]["timestampValidBits"].to_i : 0,
    s8: v["storageBuffer8BitAccess"] == "true",
    ext8: g[:extensions].include?("VK_KHR_8bit_storage"),
    sg_size: v["subgroupSize"].to_i,
    sg_min: v["minSubgroupSize"], sg_max: v["maxSubgroupSize"],
    stages: g[:stages].map { |x| flag_name(x, "SHADER_STAGE_") },
    ops: g[:ops].map { |x| flag_name(x, "SUBGROUP_FEATURE_") },
    budget_ext: g[:extensions].include?("VK_EXT_memory_budget"),
    heap_index: hi,
    heap_size: heap ? heap["size"].to_i : 0,
    heap_budget: heap && heap["budget"] ? heap["budget"].to_i : nil
  }
end

def subgroup_size_text(t)
  return t[:sg_size].to_s unless t[:sg_min] && t[:sg_max] && t[:sg_min] != t[:sg_max]
  "#{t[:sg_size]} (#{t[:sg_min]} to #{t[:sg_max]})"
end

def vulkaninfo_report(t, path, index)
  puts
  puts "From vulkaninfo (#{path}, GPU#{index})"
  show("deviceName", "#{t[:name]}, #{t[:type]}")
  show("driver", t[:driver])
  show("apiVersion", t[:api])
  show("timestampComputeAndGraphics", t[:ts_both])
  show("timestampPeriod", t[:period])
  show("compute queue family", t[:queue] ? "#{t[:queue]} of #{t[:queues]}: #{t[:queue_flags]}" : "none")
  show("timestampValidBits", t[:bits])
  show("storageBuffer8BitAccess", t[:s8])
  show("VK_KHR_8bit_storage", t[:ext8] ? "listed" : "not listed")
  show("subgroupSize", subgroup_size_text(t))
  show("subgroup stages", t[:stages].join(", "))
  show("subgroup operations", t[:ops].join(", "))
  show("VK_EXT_memory_budget", t[:budget_ext] ? "listed" : "not listed")
  heap = t[:heap_index] ? "#{t[:heap_index]}: size #{size_text(t[:heap_size])}" : "none"
  heap += ", budget #{size_text(t[:heap_budget])}" if t[:heap_budget]
  show("heap of the buffers", heap)
end

# ---- 3. The runtime's answers, by the rules of gpu_init ----

def check(name, got, want, why)
  puts "  #{name.ljust(16)} #{got.to_s.ljust(6)} #{got == want ? 'follows' : 'DIFFERS'}: #{why}"
end

def checks(rt, t)
  f = rt[:info][:features]
  puts
  puts "The runtime's answers and vulkaninfo"
  check("storage_8bit", f[:storage_8bit], t[:s8] && t[:ext8],
        "storageBuffer8BitAccess #{t[:s8]}, VK_KHR_8bit_storage #{t[:ext8] ? 'listed' : 'not listed'}")
  check("timestamp_query", f[:timestamp_query], t[:bits] > 0 && t[:period].to_f > 0,
        "timestampValidBits #{t[:bits]}, timestampPeriod #{t[:period]}")
  check("subgroups", f[:subgroups],
        t[:stages].include?("compute") && t[:ops].include?("basic") && t[:sg_size] > 0,
        "compute #{t[:stages].include?('compute') ? 'is' : 'is not'} a subgroup stage, " \
        "basic #{t[:ops].include?('basic') ? 'is' : 'is not'} an operation, size #{t[:sg_size]}")
  check("memory_budget", f[:memory_budget], t[:budget_ext],
        "VK_EXT_memory_budget #{t[:budget_ext] ? 'listed' : 'not listed'}")
  heap = rt[:heap]
  if heap == t[:heap_size]
    puts "  #{'heap_bytes'.ljust(16)} the size of heap #{t[:heap_index]}"
  elsif t[:heap_budget] && f[:memory_budget] && heap > 0 && heap < t[:heap_size]
    puts "  #{'heap_bytes'.ljust(16)} the budget of heap #{t[:heap_index]} when the device started, " \
         "smaller than its size (vulkaninfo read a budget of #{t[:heap_budget]})"
  else
    puts "  #{'heap_bytes'.ljust(16)} DIFFERS: #{heap}, where heap #{t[:heap_index].inspect} has " \
         "size #{t[:heap_size]} and budget #{t[:heap_budget].inspect}"
  end
  api = rt[:info][:api_version]
  if api == t[:api]
    puts "  #{'api_version'.ljust(16)} the same as vulkaninfo's"
  else
    puts "  #{'api_version'.ljust(16)} #{api}, where vulkaninfo has #{t[:api]}: the runtime's instance " \
         "asks for Vulkan 1.1, and this driver gives it no higher version"
  end
end

# ---- 4. The rows ----

def rows(rt, t, system)
  f = rt[:info][:features]
  now = Time.now.utc
  date = format("%04d-%02d-%02d", now.year, now.month, now.day)
  heap = rt[:heap] == t[:heap_size] ? "size" : "budget"
  ops = t[:ops].join(", ")
  ops = "#{ops} (not in compute shaders)" unless t[:stages].include?("compute")
  puts
  puts "Rows for docs/devices/README.md (put the device's link in the first cell)"
  puts "| #{t[:name]} | #{t[:driver]} | #{t[:api]} | #{system} | #{date} |"
  puts "| #{t[:name]} | #{t[:ts_both]} | #{t[:period]} | #{t[:bits]} | #{t[:s8]} | " \
       "#{subgroup_size_text(t)} | #{ops} | #{t[:budget_ext] ? 'yes' : 'no'} |"
  puts "| #{t[:name]} | #{rt[:info][:api_version]} | #{f[:storage_8bit]} | #{f[:timestamp_query]} | " \
       "#{f[:subgroups]} | #{f[:memory_budget]} | #{size_text(rt[:heap])} (#{heap}) | #{rt[:clock]} |"
end

rt = runtime_report
path = ARGV[0]
if path
  gpus = read_vulkaninfo(File.read(path))
  name = rt[:info][:device]
  index = rt[:info][:device_index]
  index = gpus.index { |g| g[:values]["deviceName"] == name } unless gpus[index] && gpus[index][:values]["deviceName"] == name
  unless index
    raise "#{path} has no device named #{name.inspect}: is it the full text output of vulkaninfo, from this machine?"
  end
  t = table_values(gpus[index])
  vulkaninfo_report(t, path, index)
  checks(rt, t)
  rows(rt, t, ARGV[1] || "?")
else
  puts
  puts "Give the text output of vulkaninfo as the argument for the rest."
end
