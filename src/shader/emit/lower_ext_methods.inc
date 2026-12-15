// Methods of `Lower` from the submodules of lower.rs (types in lower_ext.h).
// `throws WhyErr`: the Rust returns Result<_, Why>. Included inside `struct Lower`.

  // ---- rayquery.rs (lower_rayquery.cpp) ----
  void synthetic(const ir::Inst& inst, usize b, usize i, sites::Synthetic s);  // throws WhyErr
  V output(const ir::Inst& inst, u8 reg, sites::Meaning meaning, V hit, std::optional<V> t);  // throws WhyErr
  Traced ray_query(const ir::Inst& inst, sites::Synthetic s, const sites::Site& site, std::optional<V> guard);  // throws WhyErr
  SiteRay site_ray(const ir::Inst& inst, sites::Synthetic s, const sites::Site& site);  // throws WhyErr
  std::pair<V, V> ray_valid(V tmin, bool clamp_tmin, V tmax, std::array<V, 3> origin, std::array<V, 3> direction);
  std::pair<u8, u32> rtas_view(usize offset);  // throws WhyErr
  void ray_trace(const ir::Inst& inst, usize b, usize i, sites::Synthetic s, const sites::Site& site);  // throws WhyErr
  std::tuple<V, V, std::array<V, 8>> open_query(sites::Synthetic s);  // throws WhyErr
  void ray_proceed(const ir::Inst& inst, sites::Synthetic s);  // throws WhyErr
  V hit_kind(usize c, V front);
  void ray_candidate(const ir::Inst& inst, usize b, usize i, sites::Synthetic s, const sites::Site& site);  // throws WhyErr
  void ray_commit(const ir::Inst& inst, usize b, usize i, sites::Synthetic s, const sites::Site& site);  // throws WhyErr
  void ray_committed(const ir::Inst& inst, usize b, usize i, sites::Synthetic s, const sites::Site& site);  // throws WhyErr
  void body_count(usize block, sites::Synthetic s, u32 cell);
  void body_sample(sites::Synthetic s, V hit, std::span<const V> record);

  // ---- intersect.rs (lower_intersect.cpp) ----
  void bvh(const ir::Inst& inst, usize b, usize i);  // throws WhyErr
  std::vector<V> bvh_node_words(NodeAt at, std::optional<V> base, u32 offset, u32 count);
  std::pair<V, V> bvh_address(V word0, V word1, V pointer, std::optional<V> pointer_high);
  std::array<V, 4> bvh_boxes(NodeAt at, V kind, const BvhRay& ray, bool sort);
  std::array<V, 4> bvh_triangle(NodeAt at, V kind, const BvhRay& ray);

  // ---- halves.rs (lower_halves.cpp) ----
  std::optional<std::pair<u8, u32>> table_place(const resource::Source& src);
  bool read_only_as_halves(ir::Value value);
  bool format_load_read_as_halves(const ir::Inst& inst);
  bool moves_halves(const ir::Inst& inst);
  std::set<std::pair<u8, u32>> places_read_as_halves();
  std::optional<std::pair<u8, u32>> half_place(const resource::Source& src, const ir::Inst& inst);

  // ---- lower/perm.rs (lower_perm.cpp) ----
  V perm_constant(V a, V b, u32 sel);
  V perm_dynamic(V a, V b, V sv);
  V indexed_read(usize c, V m0, std::vector<V> regs);
