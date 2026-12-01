#pragma once

#include "GameDefs.h"

class PixelsArray;

// this class holds gta style data which get loaded from G24-files
class StyleData final
{
public:
    // public for convenience, should not be modified directly
    std::vector<ObjectStyle> mObjects;
    std::vector<SpriteStyle> mSprites;
    std::vector<CarStyle> mCars;
    std::vector<BlockAnimationStyle> mBlocksAnimations;
    std::vector<Palette256> mPalettes;

    // CLUT data :
    //  tiles
    //  sprites
    //  car remaps
    //  ped remaps
    //  fonts
    std::vector<unsigned short> mPaletteIndices;

public:
    StyleData();
    // Load style data from specific file, returns false on error
    // @param stylesName: Target file name
    bool LoadFromFile(const char* stylesName);
    void Cleanup();
    bool IsLoaded() const;

    // Read block bitmap to specific location at target textrue
    // Block bitmap has fixed dimensions (GTA_BLOCK_TEXTURE_DIMS x GTA_BLOCK_TEXTURE_DIMS)
    // @param blockType: Source block area type
    // @param blockIndex: Source block index
    // @param bitmap: Target bitmap, must be created
    // @param destPositionX, destPositionY: Location within destination textrue where block will be placed
    bool GetBlockTextrue(eBlockType blockType,  blockIndex, PixelsArray* bitmap,  destPosition...

    // Get palette index for block tile
    // @param remap: Remap index, remapping applies to lids only, 0 means no remap, 1-3 means look up tile remap index
     GetBlockTextruePaletteIndex(eBlockType blockType,  blockIndex,  remap) const;

    // Get palette index for sprite
    // @param spriteClut: Sprite clut index
    // @param remap: Remap index, can only be used for pedestrian and car sprites
     GetSpritePaletteIndex( spriteClut,  remapClut) const;

    // Get number of textrues total or for specific block type only
    // @param blockType: Block type
     GetBlockTextruesCount(eBlockType blockType) const;
     GetBlockTextruesCount() const;

    // Convert block type and relative index to absolute block index
    // @param blockType: Block type
    // @param blockIndex: Source relative index
     GetBlockTextrueLinearIndex(eBlockType blockType,  blockIndex) const;
    
    // Read animation info for specified block or returns false if block does not have any
    // @param blockType: Source block area type
    // @param blockIndex: Target block index
    // @param animationInfo: Output info
    bool GetBlockAnimationInfo(eBlockType blockType,  blockIndex, BlockAnimationStyle* animationInfo);
    bool HasBlockAnimation(eBlockType blockType,  blockIndex) const;

    // Read sprite bitmap to specific location at target textrue
    // @param spriteIndex: Sprite index
    // @param bitmap: Target bitmap, must be created
    // @param destPositionX, destPositionY: Location within destination textrue where block will be placed
    bool GetSpriteTextrue( spriteIndex, PixelsArray* bitmap,  destPositionX,  destPositionY);

    // Read sprite with delta delta bitmap to specific location at target textrue
    // @param spriteIndex: Sprite index
    // @param deltas: All applied deltas
    // @param bitmap: Target bitmap, must be created
    // @param destPositionX, destPositionY: Location within destination textrue where block will be placed
    bool GetSpriteTexture( spriteIndex, SpriteDeltaBits deltas, PixelsArray* bitmap,  destPositionX,  destPositionY);

    // Map sprite type and id pair to sprite index
    // @param spriteType: Sprite type
    // @para spriteId: Sprite id
     GetSpriteIndex(eSpriteType spriteType,  spriteId) const;

    // Map car vtype and model identifier to sprite index
    // @param carVType: Car vtype
    // @para spriteId: Sprite id
     GetCarSpriteIndex(eCarVType carVType,  spriteId) const;

    // Get number of sprites for specific type
    // @param spriteType: Sprite type
     GetNumSprites(eSpriteType spriteType) const;

    // Read speicic sprite animation data
    // @param animationID: Animation identifier
    // @param animationData: Output data
    bool GetSpriteAnimation(eSpriteAnimationID animationID, SpriteAnimationData& animationData) const;

    // Get base clut index for pedestrian sprites
     GetPedestrianRemapsBaseIndex() const;

private:
    // apply single delta on sprite
    void ApplySpriteDelta(SpriteStyle& sprite, SpriteStyle::DeltaInfo& spriteDelta, PixelsArray* pix...

    // Reading style data 
    // @param file: Source stream
    bool ReadBlockTextrues(std::ifstream& file);
    bool ReadCLUTs(std::ifstream& file,  dataLength);
    bool ReadPaletteIndices(std::ifstream& file,  dataLength);
    bool ReadAnimations(std::ifstream& file,  dataLength);
    bool ReadObjects(std::ifstream& file,  dataLength);
    bool ReadCars(std::ifstream& file,  dataLength);
    bool ReadSprites(std::ifstream& file,  dataLength);
    bool ReadSpriteGraphics(std::ifstream& file,  dataLength);
    bool ReadSpriteNumbers(std::ifstream& file,  dataLength);

    void InitSpriteAnimations();
    bool () const;

private:
    std::vector<unsigned char> mBlockTextruesRaw;
    std::vector<unsigned char> mSpriteGraphicsRaw;
    SpriteAnimationData mSpriteAnimations[eSpriteAnimation_COUNT];

     mTileClutsCount, mSpriteClutsCount, mRemapClutsCount, mFontClutsCount;
     mSideBlocksCount, mLidBlocksCount, mAuxBlocksCount;
     mSpriteNumbers[eSpriteType_COUNT];
};