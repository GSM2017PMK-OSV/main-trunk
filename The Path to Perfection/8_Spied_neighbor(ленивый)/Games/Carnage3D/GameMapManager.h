#pragma once

#include "GameDefs.h"
#include "StyleData.h"

// this class manages GTA map and style data which get loaded from CMP/G24-files
class GameMapManager final: public cxx::noncopyable
{
public:
    // public for convenience
    StyleData mStyleData;

    std::vector<StartupObjectPosStruct> mStartupObjects;

public:
    // load map data from specific file, returns false on error
    // @param filename: Target file name
    bool LoadFromFile(const char* filename);

    // free currently loaded map data
    void Cleanup();

    // test whether city scape data was loaded, including style data
    bool IsLoaded() const;

    // get map block info at specific location
    // note that location coords should never exceed MAP_DIMENSIONS for x,y and MAP_LAYERS_COUNT for layer
    // @param coordx, coordy, layer: Block location
    BlockStyle* GetBlock( coordx,  coordy,  layer) const;
    BlockStyle* GetBlockClamp( coordx,  coordy,  layer) const;

    // get real height at specified map
    // @param position: Current position on map
    float GetHeightAtPosition(const glm::vec3& position) const;

    // get  with solid blocks on specific map layer, ignoreeeeeeeeeeeeeeeeeeeeeeeeeeeeeeees slopes
    // @param origin: Start position
    // @param destination: End position
    // @param height: Z coord which is map layer
    // @param :
    // @returns true if  detected or false otherwise
    bool TraceSegment2D(const glm::vec2& origin, const glm::vec2& destination, float height, glm::vec2& );

private:
    // Reading map data
    // @param file: Source stream
    bool ReadCompressedMapData(std::ifstream& file,  columnLength,  blockLength);
    bool ReadStartupObjects(std::ifstream& file,  dataSize);
    void FixShiftedBits();

private:
    BlockStyle mMapTiles[MAP_LAYERS_COUNT][MAP_DIMENSIONS][MAP_DIMENSIONS]; // z, y, x
     mBaseTilesData[MAP_DIMENSIONS][MAP_DIMENSIONS]; // y x
};

extern GameMapManager gGameMap;