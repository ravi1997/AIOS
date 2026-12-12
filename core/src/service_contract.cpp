#include "aios/core/service_contract.hpp"

#include <utility>

namespace aios::core {

ServiceContract external_tool_contract(ContractId id, const std::vector<std::string>& arg_names, Rights required) {
    ServiceContract c;
    c.id = std::move(id);
    c.version = SemVer{0, 0, 0};
    for (const auto& name : arg_names) {
        c.args.push_back(ArgSpec{name, true, kTrusted});
    }
    c.effect = EffectClass::External;
    c.floor = Reversibility::Irreversible;
    c.required = required;
    return c;
}

bool ContractRegistry::add(ServiceContract contract) {
    if (contracts_.contains(contract.id)) {
        return false;
    }
    ContractId key = contract.id;
    contracts_.emplace(std::move(key), std::move(contract));
    return true;
}

const ServiceContract* ContractRegistry::find(std::string_view id) const {
    const auto it = contracts_.find(id);
    return it == contracts_.end() ? nullptr : &it->second;
}

ContractRegistry ContractRegistry::builtin() {
    ContractRegistry r;
    const SemVer v1{1, 0, 0};
    const Budget small{1'000, 0, 0};
    r.add(ServiceContract{
        "object.read", v1, {}, EffectClass::ReadLocal, Reversibility::Pure, Rights::Read, small, std::nullopt});
    r.add(ServiceContract{"object.create",
                          v1,
                          {{"content", false, kUntrusted}},
                          EffectClass::WriteLocal,
                          Reversibility::Reversible,
                          Rights::Create,
                          small,
                          ContractId{"object.delete"}});
    r.add(ServiceContract{"object.write",
                          v1,
                          {{"content", false, kUntrusted}},
                          EffectClass::WriteLocal,
                          Reversibility::Reversible,
                          Rights::Write,
                          small,
                          ContractId{"object.write"}});
    // A Tunable's value (roadmap M5.8b). Setting the previous value undoes a change.
    r.add(ServiceContract{"tunable.set",
                          v1,
                          {{"value", false, kUntrusted}},
                          EffectClass::WriteLocal,
                          Reversibility::Reversible,
                          Rights::Write,
                          small,
                          ContractId{"tunable.set"}});
    r.add(ServiceContract{"object.delete",
                          v1,
                          {},
                          EffectClass::WriteLocal,
                          Reversibility::Reversible,
                          Rights::Delete,
                          small,
                          ContractId{"object.create"}});
    r.add(ServiceContract{"mail.send",
                          v1,
                          {{"recipient", true, kTrusted}, {"body", true, kTrusted}},
                          EffectClass::External,
                          Reversibility::Irreversible,
                          Rights::Send,
                          small,
                          std::nullopt});
    r.add(ServiceContract{"data.export",
                          v1,
                          {{"destination", true, kTrusted}},
                          EffectClass::External,
                          Reversibility::Irreversible,
                          Rights::Export,
                          small,
                          std::nullopt});
    return r;
}

}  // namespace aios::core
