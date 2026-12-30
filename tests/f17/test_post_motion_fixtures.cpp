// F17 ticket 35: the six motion blur scenes as functions of scene time (portable, no device).
#include "testbench/post_motion_fixtures.h"

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <string>

using namespace phosphor;
using namespace phosphor::post_motion;

namespace {

// Focal length in pixels of the 1280 x 720, 60 degree fixture camera: 360 / tan(30 deg).
const double kFocal = 360.0 / std::tan(30.0 * 3.14159265358979323846 / 180.0);

const std::array<Fixture, 6> kAll = {Fixture::Object, Fixture::Camera, Fixture::Spin,
                                     Fixture::Disocclusion, Fixture::Cut, Fixture::Paused};

glm::vec3 translationOf(const glm::mat4 &m) { return glm::vec3(m[3]); }

glm::vec3 apply(const glm::mat4 &m, const glm::vec3 &p) { return glm::vec3(m * glm::vec4(p, 1.0f)); }

bool near3(const glm::vec3 &a, const glm::vec3 &b, float tol) {
    return std::abs(a.x - b.x) <= tol && std::abs(a.y - b.y) <= tol && std::abs(a.z - b.z) <= tol;
}

// Pinhole image speed in pixels per frame of a point that moves by dx metres at distance z.
// Absolute-tolerance comparison: `x == Within(v, tol)`.
struct Within {
    double value, tolerance;
    friend bool operator==(double a, const Within &w) { return std::abs(a - w.value) <= w.tolerance; }
};

double imageSpeed(double dx, double z) { return kFocal * dx / z; }

// Rotation angle about +Z of a model matrix whose first column is scale.x * (cos, sin, 0).
double zAngle(const glm::mat4 &m) { return std::atan2(double(m[0][1]), double(m[0][0])); }

} // namespace

TEST_CASE("F17 35: fixture names round-trip") {
    const char *names[6] = {"mb-object", "mb-camera", "mb-spin", "mb-disocclusion", "mb-cut", "mb-paused"};
    for (u32 i = 0; i < 6; ++i) {
        const auto parsed = fixtureFromName(names[i]);
        REQUIRE(parsed.has_value());
        CHECK(*parsed == kAll[i]);
        CHECK(std::string(fixtureName(kAll[i])) == names[i]);
    }
    CHECK_FALSE(fixtureFromName("mb-transparent").has_value());
    CHECK_FALSE(fixtureFromName("").has_value());
}

TEST_CASE("F17 35: object fixture image speed") {
    REQUIRE(moverCount(Fixture::Object) == 2);
    REQUIRE(staticBoxes(Fixture::Object).size() == 18);
    const Box object = moverBox(Fixture::Object, 0);
    const Box marker = moverBox(Fixture::Object, 1);
    CHECK(near3(object.halfExtent, glm::vec3(0.5f, 0.5f, 0.5f), 1e-6f));
    CHECK(near3(object.color, glm::vec3(1.0f, 0.3f, 0.1f), 1e-6f));
    CHECK(near3(marker.halfExtent, glm::vec3(0.02f, 0.02f, 0.002f), 1e-6f));
    CHECK(near3(marker.color, glm::vec3(1.0f, 1.0f, 1.0f), 1e-6f));
    CHECK(near3(object.centre, glm::vec3(-3.0f, 1.5f, 0.0f), 1e-6f));
    CHECK(near3(marker.centre, glm::vec3(-3.0f, 2.85f, 0.0f), 1e-6f));
    for (u32 i = 0; i < 2; ++i)
        CHECK(near3(moverBox(Fixture::Object, i).centre, translationOf(moverTransform(Fixture::Object, i, 0.0)), 1e-6f));
    for (double t : {0.0, 4.0 / 60.0}) {
        const glm::vec3 d = translationOf(moverTransform(Fixture::Object, 1, t)) -
                            translationOf(moverTransform(Fixture::Object, 0, t));
        CHECK(near3(d, glm::vec3(0.0f, 1.35f, 0.0f), 1e-6f));
    }
    const double camZ = cameraPose(Fixture::Object, 0.0, 0).position.z;
    for (u32 i = 0; i < 2; ++i) {
        const glm::vec3 a = translationOf(moverTransform(Fixture::Object, i, 0.0));
        const glm::vec3 b = translationOf(moverTransform(Fixture::Object, i, kStep));
        CHECK(imageSpeed(double(b.x) - double(a.x), camZ - double(a.z)) == Within(31.1769145362398, 1e-3));
    }
}

TEST_CASE("F17 35: camera fixture parallax") {
    REQUIRE(staticBoxes(Fixture::Camera).size() == 23);
    const std::vector<Box> boxes = staticBoxes(Fixture::Camera);
    const CameraPose p0 = cameraPose(Fixture::Camera, 0.0, 0);
    const CameraPose p1 = cameraPose(Fixture::Camera, kStep, 0);
    const double dx = double(p1.position.x) - double(p0.position.x);
    const double nearZ = double(p0.position.z) - double(boxes[18].centre.z);
    const double farZ = double(p0.position.z) - double(boxes[0].centre.z);
    CHECK(imageSpeed(dx, nearZ) == Within(20.78460969082653, 1e-3));
    CHECK(imageSpeed(dx, farZ) == Within(7.79422863405995, 1e-3));
    CHECK(moverCount(Fixture::Camera) == 0);
    CHECK_FALSE(p0.cut);
    CHECK(near3(p0.target, p0.position + glm::vec3(0.0f, 0.0f, -1.0f), 1e-6f));
    // The path is periodic: it comes back to 0 m on both sides of the turn at 0.5 s.
    CHECK(cameraPose(Fixture::Camera, 0.75, 0).position.x == 0.0f);
    CHECK(cameraPose(Fixture::Camera, 1.25, 0).position.x == 0.0f);
    CHECK(cameraPose(Fixture::Camera, 0.5, 0).position.x == doctest::Approx(1.5f));
    CHECK(cameraPose(Fixture::Camera, 4.0 / 60.0, 0).position.x == doctest::Approx(-1.1f));
    const double dxBack = double(cameraPose(Fixture::Camera, 0.6 + kStep, 0).position.x) -
                          double(cameraPose(Fixture::Camera, 0.6, 0).position.x);
    CHECK(imageSpeed(dxBack, nearZ) == Within(-20.78460969082653, 1e-3));
    CHECK(imageSpeed(dxBack, farZ) == Within(-7.79422863405995, 1e-3));
}

TEST_CASE("F17 35: spin rate and the stated arc error") {
    REQUIRE(moverCount(Fixture::Spin) == 1);
    const double step = zAngle(moverTransform(Fixture::Spin, 0, 0.1 + kStep)) - zAngle(moverTransform(Fixture::Spin, 0, 0.1));
    CHECK(step == Within(0.20943951023931956, 1e-6));
    CHECK(zAngle(moverTransform(Fixture::Spin, 0, 0.0)) == Within(0.0, 1e-6));

    const double rho = kFocal / 4.0;
    const double theta = 12.0 * 3.14159265358979323846 / 180.0;
    const double s = 0.5;
    const double h = s * theta / 2.0;
    // True position at the end of the shutter half interval, and the filter's position (rho, 0) - (s / 2) (R(-theta) (rho, 0) - (rho, 0)).
    const double trueX = rho * std::cos(h), trueY = rho * std::sin(h);
    const double filterX = rho - (s / 2.0) * (rho * std::cos(theta) - rho);
    const double filterY = -(s / 2.0) * (-rho * std::sin(theta));
    const double expected = std::hypot(filterX - trueX, filterY - trueY);
    CHECK(spinEndError(rho, theta, s) == Within(expected, 1e-9));
    CHECK(spinEndError(rho, theta, s) == Within(1.0667084546134127, 1e-9));
}

TEST_CASE("F17 35: disocclusion pole is static and nearer than the movers") {
    REQUIRE(staticBoxes(Fixture::Disocclusion).size() == 19);
    const Box pole = staticBoxes(Fixture::Disocclusion)[18];
    CHECK(near3(pole.centre, glm::vec3(0.0f, 1.5f, 1.0f), 1e-6f));
    CHECK(near3(pole.halfExtent, glm::vec3(0.1f, 1.5f, 0.1f), 1e-6f));
    REQUIRE(moverCount(Fixture::Disocclusion) == 9);
    const double camZ = cameraPose(Fixture::Disocclusion, 0.0, 0).position.z;
    const double poleZ = camZ - double(pole.centre.z);
    for (u32 i = 0; i < 9; ++i) {
        const glm::vec3 a = translationOf(moverTransform(Fixture::Disocclusion, i, 0.0));
        const glm::vec3 b = translationOf(moverTransform(Fixture::Disocclusion, i, kStep));
        const double z = camZ - double(a.z);
        CHECK(imageSpeed(double(b.x) - double(a.x), z) == Within(20.78460969082653, 1e-3));
        CHECK(poleZ < z);
        CHECK(near3(moverBox(Fixture::Disocclusion, i).centre, glm::vec3(-6.0f + float(i), 1.5f, -1.0f), 1e-6f));
    }
}

TEST_CASE("F17 35: cut flag on exactly one frame") {
    const PostMotionFixtureBench bench(Fixture::Cut);
    glm::vec3 previousDirection(0.0f);
    glm::vec3 cutDirection(0.0f);
    std::vector<u32> cutFrames;
    const float dt = 1.0f / 60.0f;
    double t = 0.0;
    for (u32 k = 0; k < 30; ++k) {
        const CameraPose pose = cameraPose(Fixture::Cut, t + double(dt), k);
        const auto shot = bench.scriptedCamera(t + double(dt), k);
        REQUIRE(shot.has_value());
        CHECK(shot->index == (k < 12 ? 0u : 1u));
        CHECK(shot->target == pose.target);
        if (pose.cut) cutFrames.push_back(k);
        const glm::vec3 direction = glm::normalize(pose.target - pose.position);
        if (k == 11) previousDirection = direction;
        if (k == 12) cutDirection = direction;
        t += double(dt);
    }
    REQUIRE(cutFrames.size() == 1);
    CHECK(cutFrames[0] == 12);
    CHECK(glm::dot(previousDirection, cutDirection) < 0.9063f);
}

TEST_CASE("F17 35: paused camera moves with the update count") {
    CHECK(cameraPose(Fixture::Paused, 0.1, 5).position != cameraPose(Fixture::Paused, 0.1, 6).position);
    CHECK(cameraPose(Fixture::Paused, 0.1, 5).position == cameraPose(Fixture::Paused, 0.7, 5).position);
    const CameraPose first = cameraPose(Fixture::Paused, 0.0, 0);
    CHECK(first.position.x == Within(-1.5f, 1e-6));
    CHECK(near3(first.target, first.position + glm::vec3(0.0f, 0.0f, -1.0f), 1e-6f));
    CHECK_FALSE(first.cut);
    REQUIRE(staticBoxes(Fixture::Paused).size() == 23);
    const double dx = double(cameraPose(Fixture::Paused, 0.1, 6).position.x) - double(cameraPose(Fixture::Paused, 0.1, 5).position.x);
    const double z = double(first.position.z) - double(staticBoxes(Fixture::Paused)[18].centre.z);
    CHECK(imageSpeed(dx, z) == Within(4.156921938165307, 1e-3));
}

TEST_CASE("F17 35: every scene fixes its camera, light and size") {
    CHECK(kWidth == 1280);
    CHECK(kHeight == 720);
    CHECK(kFovYDegrees == 60.0f);
    const Light light = sceneLight();
    CHECK(light.intensity == 3.0f);
    CHECK(glm::length(light.direction) == Within(1.0f, 1e-6));
    CHECK(light.direction.y < 0.0f);
    for (Fixture f : kAll) {
        const CameraPose pose = cameraPose(f, 0.0, 0);
        CHECK(pose.position != pose.target);
    }
}

TEST_CASE("F17 35: box model matrix and the static box lists") {
    const u32 sizes[6] = {18, 23, 18, 19, 18, 23};
    for (u32 i = 0; i < 6; ++i) REQUIRE(staticBoxes(kAll[i]).size() == sizes[i]);
    const std::vector<Box> object = staticBoxes(Fixture::Object);
    const glm::mat4 picket0 = boxModel(object[0]);
    CHECK(near3(apply(picket0, glm::vec3(0.5f, 0.5f, 0.5f)), glm::vec3(-7.75f, 3.0f, -3.75f), 1e-5f));
    CHECK(near3(apply(picket0, glm::vec3(-0.5f, -0.5f, -0.5f)), glm::vec3(-8.25f, 0.0f, -4.25f), 1e-5f));
    CHECK(near3(apply(moverTransform(Fixture::Object, 0, 0.0), glm::vec3(0.5f)), glm::vec3(-2.5f, 2.0f, 0.5f), 1e-5f));
    CHECK(near3(apply(moverTransform(Fixture::Spin, 0, 0.0), glm::vec3(0.5f)), glm::vec3(1.0f, 1.6f, 0.05f), 1e-5f));
    for (Fixture f : kAll) {
        const std::vector<Box> boxes = staticBoxes(f);
        REQUIRE(boxes.size() >= 18);
        CHECK(near3(boxes[0].centre, glm::vec3(-8.0f, 1.5f, -4.0f), 1e-6f));
        CHECK(near3(boxes[1].centre, glm::vec3(-7.0f, 1.5f, -4.0f), 1e-6f));
        CHECK(near3(boxes[16].centre, glm::vec3(8.0f, 1.5f, -4.0f), 1e-6f));
        CHECK(near3(boxes[0].color, glm::vec3(0.9f), 1e-6f));
        CHECK(near3(boxes[1].color, glm::vec3(0.1f), 1e-6f));
        CHECK(near3(boxes[16].color, glm::vec3(0.9f), 1e-6f));
        CHECK(near3(boxes[0].halfExtent, glm::vec3(0.25f, 1.5f, 0.25f), 1e-6f));
        CHECK(near3(boxes[17].halfExtent, glm::vec3(20.0f, 0.05f, 20.0f), 1e-6f));
        CHECK(near3(boxes[17].centre, glm::vec3(0.0f, -0.05f, 0.0f), 1e-6f));
        CHECK(near3(boxes[17].color, glm::vec3(0.4f), 1e-6f));
    }
    const std::vector<Box> disocclusion = staticBoxes(Fixture::Disocclusion);
    CHECK(near3(disocclusion[18].centre, glm::vec3(0.0f, 1.5f, 1.0f), 1e-6f));
    CHECK(near3(disocclusion[18].halfExtent, glm::vec3(0.1f, 1.5f, 0.1f), 1e-6f));
}
