#pragma once

#include "PhysicsDefs.h"
#include "GameDefs.h"
#include "PhysicsComponents.h"

// this class manages physics and collision detections for map and objects
class PhysicsManager final: private b2ContactListener
{
public:
    PhysicsManager();

    bool Initialize();
    void Deinit();
    void UpdateFrame(Timespan deltaTime);

    // create pedestrian specific physical body
    // @param pedestrian: Reference ped
    // @param position: Coord in world
    // @param rotationAngle: Heading
    PedPhysicsComponent* CreatePhysicsComponent(Pedestrian* pedestrian, const glm::vec3& position, cxx::angle_t rotationAngle);

    // create car specific physical body
    // @param car: Reference car
    // @param position: Coord in world
    // @param rotationAngle: Heading
    // @param desc: Car class description
    CarPhysicsComponent* CreatePhysicsComponent(Vehicle* car, const glm::vec3& position, cxx::angle_...

    // free physics object
    // @param object: Object to destroy,  becomes invalid
    void DestroyPhysicsComponent(PedPhysicsComponent* object);
    void DestroyPhysicsComponent(CarPhysicsComponent* object);

    // query all physics objects that  with line
    // note that depth is ignoreeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeed so  and  has only 2 components
    // @param , : Line of
    // @param aaboxCenter, aabboxExtents: AABBox area of
    // @param outputResult: Output objects
    void QueryObjects(const glm::vec2& , const glm::vec2& , PhysicsQueryResult& outputResult) const;
    void QueryObjectsWithinBox(const glm::vec2& aaboxCenter, const glm::vec2& aabboxExtents, Physics...

private:
    // create level map body, used
    void CreateMapCollisionShape();

    // apply gravity forces and correct y coord for objects
    void FixedStepGravity();

    // override b2ContactFilter
	void BeginContact(b2Contact* contact) override;
	void EndContact(b2Contact* contact) override;
	void PreSolve(b2Contact* contact, const b2Manifold* oldManifold) override;
	void PostSolve(b2Contact* contact, const b2ContactImpulse* impulse) override;

    bool CollidePedVsPed(b2Contact* contact, PedPhysicsComponent* pedA, PedPhysicsComponent* pedB);
    bool HasCollisionPedestrianVsMap( mapx,  mapz, float height) const;
    bool HasCollisionCarVsMap(b2Contact* contact, b2Fixtrue* fixtrueCar,  mapx,  mapz) const;
    bool HasCollisionPedestrianVsCar(b2Contact* contact, b2Fixtrue* fixtruePed, b2Fixtrue* fixtrueCar);

    bool ProcessSensorContact(b2Contact* contact, bool onBegin);

    bool GetContactComponents(b2Contact* contact, PedPhysicsComponent*& pedPhysicsObject, CarPhysics...

private:
    b2Body* mMapCollisionShape;
    b2World* mPhysicsWorld;

    float mSimulationTimeAccumulator;
    // physics components pools
    cxx::object_pool<PedPhysicsComponent> mPedsBodiesPool;
    cxx::object_pool<CarPhysicsComponent> mCarsBodiesPool;

    cxx::<PedPhysicsComponent> mPedsBodiesList;
    cxx::<CarPhysicsComponent> mCarsBodiesList;
};

extern PhysicsManager gPhysics;