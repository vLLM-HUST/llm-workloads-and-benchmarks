// No NPU, CANN, or nlohmann linkage. Supply deterministic dependencies to extracted CANN bodies.
#include <bits/stdc++.h>
using namespace std;
#define OP_LOGI(...) ((void)0)
#define OP_LOGW(...) ((void)0)
#define OP_LOGD(...) ((void)0)
#define OP_LOGE(...) ((void)0)
#define OP_LOGE_FOR_FILE_OPERATION_ERROR_PARSE_WITH_INVALID_CONTENT(...) ((void)0)
#define MM_SYS_GET_ENV(x, v) v = getenv(x)
#define MM_ENV_ASCEND_HOME_PATH "ASCEND_HOME_PATH"
#define MM_ENV_ASCEND_CUSTOM_OPP_PATH "ASCEND_CUSTOM_OPP_PATH"
#define MM_ENV_ASCEND_OPP_PATH "ASCEND_OPP_PATH"
#define NNOPBASE_ASSERT_TRUE_RETVAL(x) \
    do { \
        if (!(x)) return -1; \
    } while (false)
#define NNOPBASE_ASSERT_NOTNULL_RETVAL(x) NNOPBASE_ASSERT_TRUE_RETVAL(x)
#define NNOPBASE_ASSERT_OK_RETVAL(x) \
    do { \
        auto st_ = (x); \
        if (st_ != 0) return st_; \
    } while (false)
using NnopbaseChar = char;
using NnopbaseUChar = unsigned char;
using aclnnStatus = int;
constexpr int OK = 0, EN_OK = 0, ACLNN_ERR_PARAM_INVALID = -1, NNOPBASE_FILE_PATH_MAX_LEN = 4096,
              NNOPBASE_NORM_MAX_BIN_BUCKETS = 1;
constexpr char NNOPBASE_SIMPLIFIED_KEY_MODE_JSON_KEY[] = "simplifiedKeyMode";
constexpr int NNOPBASE_SIMPLIFIED_KEY_MODE_CUSTOMIZED = 2;
int mmRealPath(const char *, char *, int) { return -1; }
int mmIsDir(const char *s) { return filesystem::is_directory(s) ? EN_OK : -1; }
namespace gert {
enum class OppImplVersionTag { kOpp, kOppKernel, kVersionEnd };
}
using Tag = gert::OppImplVersionTag;
using Paths = vector<pair<string, Tag>>;
namespace op::internal {
template <class T, class P> T *PtrCastTo(P *p) { return reinterpret_cast<T *>(p); }
} // namespace op::internal
namespace nnopbase {
struct IndvSoc {
    static IndvSoc GetInstance() { return {}; }
    string GetCurSocVersion() { return "ascend910"; }
};
} // namespace nnopbase
struct NnopbaseRegInfo;
struct Payload {
    void Clear() {
        verbose.clear();
        len = 0;
        hashKey = 0;
    }
    size_t hashKey = 0;
    uint32_t len = 0;
    vector<uint8_t> verbose;
};
struct NnopbaseBinInfo {
    DoubleListNode dllNode;
    Payload binInfoKey;
    NnopbaseRegInfo *regInfo = nullptr;
    string binPath;
};
struct Bucket {
    DList head;
    bool isVisit = false;
    Bucket() { DoubleListInit(&head); }
};
struct Tbl {
    Bucket buckets[1];
}; // force every key into the same bucket to exercise exact matching
struct NnopbaseRegInfo {
    DoubleListNode dllNode;
    struct {
        string opType;
        uint64_t hashKey;
    } key;
    void *tiling = nullptr;
    void *genSimplifiedKey = nullptr;
    bool isActive = false, customizedSimplifiedKey = false, hasStaticShapeBin = false;
    Tbl binTbl;
};
struct NnopbaseJsonInfo {
    string opType, path;
    vector<string> keys;
    bool customizedSimplifiedKey = false, isStaticShape = false;
};
struct NnopbaseBinCollector {
    string oppPath;
    Tbl regInfoTbl;
    ~NnopbaseBinCollector() {
        auto &list = regInfoTbl.buckets[0].head;
        while (list.count > 0) {
            auto r = reinterpret_cast<NnopbaseRegInfo *>(list.node.next);
            auto &bins = r->binTbl.buckets[0].head;
            while (bins.count > 0) {
                auto bin = reinterpret_cast<NnopbaseBinInfo *>(bins.node.next);
                DoubleListRemove(&bin->dllNode, &bins);
                delete bin;
            }
            DoubleListRemove(&r->dllNode, &list);
            delete r;
        }
    }
};
int NnopbaseCollectorSetTiling(const NnopbaseJsonInfo &, void **, void **g, Tag) {
    *g = g;
    return OK;
}
void NnopbaseCollectorInitBinTbl(Tbl *) {}
uint64_t NnopbaseHashBinary(const unsigned char *, size_t) { return 0; }
struct StaticKernelPlatformInfo {};
bool MatchBinWithPlatformInfo(const NnopbaseBinInfo *, const StaticKernelPlatformInfo *) {
    return true;
}
uint8_t *NnopbaseAppend1Byte(uint8_t *p, uint8_t c) {
    *p = c;
    return p + 1;
}
int NnopbaseCollectorConvertStaticVerbKey(const char *, uint8_t *, uint32_t *) { abort(); }
struct State {
    vector<string> attempts, added;
    int readFailures = 0, registrationFailures = 0;
    bool reverse = false, sameMode = false, missingPackages = true;
    bool failSecondRegistration = false;
    int addCalls = 0;
} state;
namespace nlohmann {
struct Bin {
    string key;
};
struct Item {
    int mode = 0;
    vector<Bin> bins;
    const Item &operator[](const char *) const { return *this; }
    bool operator==(int n) const { return n == mode; }
    auto begin() const { return bins.begin(); }
    auto end() const { return bins.end(); }
};
struct json {
    vector<Item> ops;
    struct It {
        vector<Item>::const_iterator p;
        bool operator!=(const It &o) const { return p != o.p; }
        void operator++() { ++p; }
        string key() const { return "StubCustomOp"; }
        const Item &value() const { return *p; }
    };
    It begin() const { return {ops.begin()}; }
    It end() const { return {ops.end()}; }
};
} // namespace nlohmann
const string A = "tree/vendors/A", B = "tree/vendors/B", builtin = "tree/built-in";
int NnopbaseReadJsonConfig(const string &s, nlohmann::json &j) {
    auto pos = s.find("/op_impl/");
    string p = s.substr(0, pos), suffix = s.substr(s.find("/ascend910/") + 11);
    bool split = suffix != "binary_info_config.json";
    state.attempts.push_back(split ? p + "#" + suffix.substr(0, suffix.find('/')) : p);
    if (state.readFailures > 0) {
        --state.readFailures;
        return -10;
    }
    if (split && state.missingPackages) return -10;
    j = {};
    if (p == builtin) return -10;
    bool custom = state.sameMode || ((p == A || p == "tree/vendors/./A") != state.reverse);
    j.ops.push_back(
        {custom ? 2 : 0,
         {{custom ? "StubCustomOp/d=0,p=0/diy,99" : "StubCustomOp/d=0,p=0/0,2/0,2/0,2/0,2"}}});
    return OK;
}
int NnopbaseUpdateCommonJsonInfo(const nlohmann::Bin &b, const string &path, NnopbaseJsonInfo &j,
                                 string) {
    j.keys = {b.key};
    j.path = path.substr(0, path.find("/op_impl/"));
    return OK;
}
// @registry
int NnopbaseCollectorAddBinInfo(const string &, NnopbaseRegInfo *reg, const NnopbaseJsonInfo &j,
                                const uint8_t *key, uint32_t len) {
    ++state.addCalls;
    if (state.registrationFailures > 0) {
        --state.registrationFailures;
        return -11;
    }
    if (state.failSecondRegistration && state.addCalls == 2) return -11;
    state.added.push_back(j.path);
    auto bin = new NnopbaseBinInfo();
    bin->binInfoKey.verbose.assign(key, key + len);
    bin->binInfoKey.len = len;
    bin->binPath = j.path;
    NnopbaseCollectorInsertBinInfo(reg, bin);
    return OK;
}
struct NnopbaseExecutor {
    NnopbaseRegInfo *regInfo;
    struct Args {
        NnopbaseBinInfo *binInfo = nullptr;
    } argsStorage;
    Args *args = &argsStorage;
    Payload binInfoKey;
    const char *opType = "StubCustomOp";
};
struct DynamicKeySegments {
    enum class Id { kOpHead, kDeterministicLevel, kSimplifiedKey, kTensorDescriptorKey };
    NnopbaseExecutor &executor;
    explicit DynamicKeySegments(NnopbaseExecutor &e) : executor(e) {}
    int InitOpHead() { return 0; }
    int InitDeterministicLevel() { return 0; }
    int InitTensorDescriptorKey() { return 0; }
    int InitCustomizedSimplifiedKey() { return executor.regInfo->genSimplifiedKey ? 0 : -1; }
    NnopbaseBinInfo *FindWithLayout(Payload &p, NnopbaseRegInfo *reg, initializer_list<Id> layout) {
        auto &k = p.verbose;
        k.clear();
        for (auto id : layout)
            switch (id) {
            case Id::kOpHead: {
                string name = "StubCustomOp";
                k.assign(name.begin(), name.end());
                k.push_back(0);
                k.push_back(0);
                break;
            }
            case Id::kDeterministicLevel:
                k.push_back(0);
                break;
            case Id::kSimplifiedKey: {
                string s = "diy,99";
                k.insert(k.end(), s.begin(), s.end());
                break;
            }
            case Id::kTensorDescriptorKey:
                for (int i = 0; i < 4; ++i) {
                    k.push_back(0);
                    k.push_back(2);
                }
                break;
            }
        return NnopbaseCollectorFindBinInfo(reg, 0, k.data(), k.size(), nullptr);
    }
};
struct KernelLookupHelper {
    static bool FindDynamicBinInfo(NnopbaseExecutor *);
};

NnopbaseBinInfo *NnopbaseCollectorFindBinInfo(NnopbaseRegInfo *r, size_t k, const uint8_t *p,
                                              uint32_t n) {
    return NnopbaseCollectorFindBinInfo(r, k, p, n, nullptr);
}
int fill925(NnopbaseExecutor *e, bool custom) {
    auto &v = e->binInfoKey.verbose;
    string name = "StubCustomOp";
    v.assign(name.begin(), name.end());
    v.push_back(0);
    v.push_back(0);
    if (custom) {
        string key = "diy,99";
        v.insert(v.end(), key.begin(), key.end());
    } else
        for (int i = 0; i < 4; ++i) {
            v.push_back(0);
            v.push_back(2);
        }
    e->binInfoKey.len = v.size();
    return OK;
}
int NnopbaseExecutorGenCustomizedDynamicKey(NnopbaseExecutor *e) { return fill925(e, true); }
int NnopbaseExecutorGenDynamicKey(NnopbaseExecutor *e) { return fill925(e, false); }

// @dispatch
// On stable files, retry failures and preserve all successful registrations and lookup results.
template <typename Scan>
auto simulate(Scan scan, const Paths &paths, int bi, int read, int add, bool toggle, bool reverse) {
    NnopbaseBinCollector collector;
    state = {};
    state.readFailures = read;
    state.registrationFailures = add;
    state.failSecondRegistration = toggle;
    state.reverse = reverse;
    const int code = scan(&collector, paths, bi);
    auto *reg = NnopbaseCollectorFindRegInfoInTbl(&collector, "StubCustomOp", 0);
    string winner;
    if (reg) {
        NnopbaseExecutor exec{reg};
        if (KernelLookupHelper::FindDynamicBinInfo(&exec)) winner = exec.args->binInfo->binPath;
    }
    return tuple{
        code,  state.added, state.addCalls, reg != nullptr, reg && reg->customizedSimplifiedKey,
        winner};
}
void stress() {
    size_t cases = 0;
    const Paths entries{{A, Tag::kOpp}, {B, Tag::kOpp}, {A, Tag::kOppKernel}};
    for (int len = 1, num = 3; len <= 5; ++len, num *= 3) {
        for (int code = 0; code < num; ++code) {
            Paths paths;
            for (int i = 0, n = code; i < len; ++i, n /= 3)
                paths.push_back(entries[n % 3]);
            // The five independent flags enumerate 32 settings for each path sequence.
            for (int flags = 0; flags < 32; ++flags) {
                auto measure = [&](auto scan) {
                    return simulate(scan, paths, (flags & 1) ? len - 1 : -1,
                                    bool(flags & 2), bool(flags & 4), flags & 8, flags & 16);
                };
                auto earlier = measure(original::NnopbaseCollectorGetDynamicKernelPathAndReadConfig);
                auto priorReads = state.attempts.size();
                auto replay = measure(candidate::NnopbaseCollectorGetDynamicKernelPathAndReadConfig);
                assert(earlier == replay && state.attempts.size() <= priorReads);
                ++cases;
            }
        }
    }
    assert(cases == 11616);
    cout << "paired cases " << cases << endl;
}
template <typename Loader, typename Scan>
void check(const string &ver, Loader load, Scan scan, const vector<string> &pkgs) {
    for (int i = 0; i < 3; ++i) {
        state = {};
        state.reverse = i == 1;
        state.sameMode = i == 2;
        NnopbaseBinCollector collector;
        Paths paths;
        int32_t bi = -1;
        load(&collector, paths, bi);
        assert((paths ==
                Paths{{A, Tag::kOpp}, {B, Tag::kOpp}, {A, Tag::kOpp}, {builtin, Tag::kOpp}}) &&
               bi == 3);
        assert(scan(&collector, paths, bi) == OK);
        auto *reg = NnopbaseCollectorFindRegInfoInTbl(&collector, "StubCustomOp", 0);
        assert(reg);
        NnopbaseExecutor exec{reg};
        assert(ver == "v9.2.5" ? NnopbaseExecutorGetDynamicBinInfo(&exec)
                               : KernelLookupHelper::FindDynamicBinInfo(&exec));
        string chosen = exec.args->binInfo->binPath;
        int reads = count(state.attempts.begin(), state.attempts.end(), A);
        int writes = count(state.added.begin(), state.added.end(), A);
        const bool old = ver == "master" || ver == "v9.2.5";
        assert(reads == (old ? 2 : 1));
        assert(writes == (ver == "skip" ? 1 : 2));
        assert(chosen == (ver == "skip" && !state.sameMode ? B : A));
        cout << ver << " "
             << (i == 0   ? "mode202"
                 : i == 1 ? "mode020"
                          : "mode222")
             << " " << reads << " " << writes << " " << (reg->customizedSimplifiedKey ? 2 : 0)
             << " " << (chosen == A ? "A" : "B") << endl;
        assert(state.attempts.back() == builtin);
        for (size_t j = 0; j < pkgs.size(); ++j)
            assert(state.attempts[reads + 1 + j] == builtin + "#" + pkgs[j]);
    }
    auto v = pair{A, Tag::kOpp};
    for (int i = 0; i < 2; ++i) {
        NnopbaseBinCollector collector;
        state = {};
        if (i)
            state.readFailures = 1;
        else
            state.registrationFailures = 1;
        assert(scan(&collector, Paths{v, v}, -1) == OK);
        assert(state.attempts.size() == 2 && state.added == vector<string>{A});
        cout << ver << " " << (i ? "read_error" : "registration_error") << " "
             << state.attempts.size() << " " << state.addCalls << " " << state.added.size() << endl;
    }
    {
        NnopbaseBinCollector c;
        state = {};
        state.readFailures = 99;
        assert(scan(&c, Paths{v, v}, -1) == ACLNN_ERR_PARAM_INVALID && state.attempts.size() == 2);
        assert(scan(&c, Paths{}, -1) == ACLNN_ERR_PARAM_INVALID);
    }
    {
        NnopbaseBinCollector c;
        state = {};
        assert(scan(&c, Paths{v, {A, Tag::kOppKernel}, {"tree/vendors/./A", Tag::kOpp}}, -1) == OK);
        assert(state.attempts.size() == 3 && state.added.size() == 3);
    }
    {
        NnopbaseBinCollector c;
        state = {};
        assert(scan(&c, Paths{v, v}, 1) == OK);
        assert(state.attempts.size() == 2 + pkgs.size() && state.added.size() == 2);
        state = {};
        state.missingPackages = false;
        assert(scan(&c, Paths{v, v}, 1) == OK);
        assert(state.attempts.size() == 1 + pkgs.size() && state.added.size() == 1 + pkgs.size());
    }
    {
        NnopbaseBinCollector c;
        state = {};
        for (int i = 0; i < 2; ++i)
            assert(scan(&c, Paths{v, v}, -1) == OK);
        assert(state.attempts.size() == ((ver == "master" || ver == "v9.2.5") ? 4 : 2));
    }
    {
        NnopbaseBinCollector c;
        state = {};
        state.failSecondRegistration = true;
        assert(scan(&c, Paths{v, v, v}, -1) == OK);
        assert(state.attempts.size() == (ver == "skip" ? 1U : ver == "replay" ? 2U : 3U));
        assert(state.addCalls == (ver == "skip" ? 1 : 3));
        cout << ver << " second_registration_error " << state.attempts.size() << " "
             << state.addCalls << " " << state.added.size() << endl;
    }
}
#define TEST(name, label) \
    check(label, name::NnopbaseGetBasePath, \
          name::NnopbaseCollectorGetDynamicKernelPathAndReadConfig, name::OPS_PATH_VEC)
int main() {
    TEST(old925, "v9.2.5");
    TEST(original, "master");
    TEST(skip, "skip");
    TEST(candidate, "replay");
    stress();
}
