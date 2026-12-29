// Prints what model.py takes from the code and not from a hand list: option rows, capture signals, scenario facts.
#include "options/launch_options.h"
#include "options/launch_options_f16.h"
#include "options/option_table.h"
#include "core/capture_signals.h"
#include "testbench/scenario_catalogue.h"
#include "testbench/reflection_validation.h"
#include "testbench/lighting_validation.h"
#include <cstdio>
#include <iostream>
#include <string>
using namespace phosphor;
int main() {
    for (const Option& x : launchOptionTable())
        std::printf("row\t%.*s\t%.*s\t%d\n", int(x.name.size()), x.name.data(), int(x.value.size()), x.value.data(), int(x.needs));
    for (size_t i = 0; i < CAPTURE_SIGNALS.size(); ++i)
        std::printf("signal\t%.*s\t%zu\n", int(CAPTURE_SIGNALS[i].name.size()), CAPTURE_SIGNALS[i].name.data(), i);
    for (auto s : ReflectionValidation::scenarios()) std::printf("reflection\t%.*s\n", int(s.size()), s.data());
    for (auto s : LightingValidation::scenarios()) std::printf("lighting\t%.*s\n", int(s.size()), s.data());
    std::string name;
    while (std::getline(std::cin, name)) { // candidate scenario names, one per line
        const ScenarioFacts f = materialScenario(name);
        if (f.family != ScenarioFamily::None)
            std::printf("material\t%s\t%d\t%d\t%d\t%d\n", name.c_str(), int(f.family), f.environment > 0.0f,
                        int(transparencyToggleAccepted(name, f.toggles)), int(f.specularGrid));
    }
}
