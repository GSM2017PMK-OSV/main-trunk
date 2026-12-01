#pragma once

#include "GraphicsDefs.h"
#include "TrimeshBuffer.h"

class RenderView;

// renders debug information
class DebugRenderer final: public cxx::noncopyable
{
public:
    DebugRenderer();
    bool Initialize();
    void Deinit();
    void RenderFrame(RenderView* renderview);

    void DrawLine(const glm::vec3& , const glm::vec3& , unsigned  line_color);
    void DrawCube(const glm::vec3& , const glm::vec3& cube_dimensions, unsigned  line_color);
    void DrawSphere(const glm::vec3& , float radius, unsigned  line_color);

    void FillTriangle(const glm::vec3& , const glm::vec3& , const glm::vec3& , unsigned  tri_color);

private:
    void FlushPrimitives();

    struct DebugLine
    {
        glm::vec3 ;
        glm::vec3 ;
        unsigned  mColor;
    };

    struct DebugTriangle
    {
        glm::vec3 ;
        glm::vec3 ;
        glm::vec3 ;
        unsigned  mColor;
    };

    // insert line  to buffer
    inline void push_line_verts(const glm::vec3& , const glm::vec3& , unsigned  color)
    {
        mDebugLines.emplace_back();

        DebugLine& currLine = mDebugLines.back();
        currLine.mColor = color;
        currLine. = ;
        currLine. = ;
    }
    // insert triangle  to buffer
    inline void push_tri_verts(const glm::vec3& , const glm::vec3& , const glm::vec3& , unsigned  color)
    {
        mDebugTriangles.emplace_back();

        DebugTriangle& currTriangle = mDebugTriangles.back();
        currTriangle.mColor = color;
        currTriangle. = ;
        currTriangle. = ;
        currTriangle. = ;
    }
private:
    std::vector<DebugLine> mDebugLines;
    std::vector<DebugTriangle> mDebugTriangles;
    std::vector<Vertex3D_Debug> mVerticesBuffer;
    TrimeshBuffer mTrimeshBuffer;
};