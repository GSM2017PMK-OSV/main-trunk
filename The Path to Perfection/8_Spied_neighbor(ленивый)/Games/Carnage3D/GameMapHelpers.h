#pragma once

#include "GameDefs.h"

class GameMapManager;
class GameMapHelpers final
{
public:
    // construct mesh for specified city area and layer
    // @param cityScape: City scape data
    // @param area: Target map rect
    // @param layerIndex: Target map layer, see MAP_LAYERS_COUNT
    // @param meshData: Output mesh data
    static bool BuildMapMesh(GameMapManager& city, const Rect2D& area,  layerIndex, MapMeshData& meshData);
    static bool BuildMapMesh(GameMapManager& city, const Rect2D& area, MapMeshData& meshData);

    // compute height for specific block slope type
    // @param slope: Index
    // @param posx, posy: Position within block in range [0, 1]
    static float GetSlopeHeight( slope, float posx, float posy);
    static float GetSlopeHeightMin( slope);
    static float GetSlopeHeightMax( slope);

private:
    GameMapHelpers();
    // 
    static void PutBlockFace(GameMapManager& city, MapMeshData& meshData,  x,  y,  z, eBloc...
};