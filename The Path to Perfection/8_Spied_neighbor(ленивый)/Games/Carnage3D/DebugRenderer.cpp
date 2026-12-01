#include "stdafx.h"
#include "DebugRenderer.h"
#include "RenderingManager.h"
#include "RenderView.h"

static struct DebugSpherePrecomp
{
    DebugSpherePrecomp()
    {
        auto  = [](float theta, float phi) -> glm::vec3
        {
            glm::vec3 ;
            theta = glm::radians(theta);
            phi = glm::radians(phi);
            .x = sinf(theta) * sinf(phi);
            .y = cosf(phi);
            .z = cosf(theta) * sinf(phi);
            return ;
        };

         iline = 0;
        for (float j = 0.0f; j < 180.0f; j += 45.0f)
        {
            for (float i = 0.0f; i < 360.0f; i += 45.0f)
            {
                glm::vec3 p1 = (i, j);
                glm::vec3 p2 = (i + 45.0f, j);
                glm::vec3 p3 = (i, j + 45.0f);
                glm::vec3 p4 = (i + 45.0f, j + 45.0f);
            
                lines[iline++] = { p1, p2 };
                lines[iline++] = { p3, p4 };
                lines[iline++] = { p1, p3 };
                lines[iline++] = { p2, p4 };
            }
        }
    }

    struct Line
    {
        glm::vec3 p0;
        glm::vec3 p1;
    };

    Line lines[128];

} sg_sphere;

DebugRenderer::DebugRenderer()
{
    mDebugLines.reserve(2048);
    mDebugTriangles.reserve(2048);
    mVerticesBuffer.reserve(4096);
}

bool DebugRenderer::Initialize()
{
    return true;
}

void DebugRenderer::Deinit()
{
    mTrimeshBuffer.Deinit();
}

void DebugRenderer::RenderFrame(RenderView* renderview)
{
    debug_assert(renderview);

    if (mDebugLines.empty() && mDebugTriangles.empty())
        return;

    gRenderManager.mDebugProgram.Activate();
    gRenderManager.mDebugProgram.UploadCameraTransformMatrices(renderview->mRenderCamera);
    FlushPrimitives();
    gRenderManager.mDebugProgram.Deactivate();
}

void DebugRenderer::FlushPrimitives()
{
     numLines = mDebugLines.size();
    // push line vertices
    {
        for (const DebugLine& currLine: mDebugLines)
        {
            mVerticesBuffer.emplace_back();
            {
                Vertex3D_Debug& vertex = mVerticesBuffer.back();
                vertex.mPosition = currLine.;
                vertex.mColor = currLine.mColor;
            }
            mVerticesBuffer.emplace_back();
            {
                Vertex3D_Debug& vertex = mVerticesBuffer.back();
                vertex.mPosition = currLine.;
                vertex.mColor = currLine.mColor;
            }
        }
    }

     numTriangles = mDebugTriangles.size();
    // push triangle vertices
    {
        for (const DebugTriangle& currTriangle: mDebugTriangles)
        {
            mVerticesBuffer.emplace_back();
            {
                Vertex3D_Debug& vertex = mVerticesBuffer.back();
                vertex.mPosition = currTriangle.;
                vertex.mColor = currTriangle.mColor;
            }
            mVerticesBuffer.emplace_back();
            {
                Vertex3D_Debug& vertex = mVerticesBuffer.back();
                vertex.mPosition = currTriangle.;
                vertex.mColor = currTriangle.mColor;
            }
            mVerticesBuffer.emplace_back();
            {
                Vertex3D_Debug& vertex = mVerticesBuffer.back();
                vertex.mPosition = currTriangle.;
                vertex.mColor = currTriangle.mColor;
            }
        }
    }

     numVertices = mVerticesBuffer.size();

    if (numVertices == 0)
        return;

    Vertex3D_Debug_Format vFormat;
    mTrimeshBuffer.SetVertices(numVertices * Sizeof_Vertex3D_Debug, mVerticesBuffer.data());
    mTrimeshBuffer.Bind(vFormat);

    if (numLines > 0)
    {
        gGraphicsDevice.RenderPrimitives(ePrimitiveType_Lines, 0, numLines * 2);
    }

    if (numTriangles > 0)
    {
        gGraphicsDevice.RenderPrimitives(ePrimitiveType_Triangles, numLines * 2, numTriangles * 3);
    }

    mVerticesBuffer.clear();
    mDebugLines.clear();
    mDebugTriangles.clear();
}

void DebugRenderer::DrawLine(const glm::vec3& , const glm::vec3& , unsigned  line_color)
{
    push_line_verts(, , line_color);
}

void DebugRenderer::FillTriangle(const glm::vec3& , const glm::vec3& , const glm::vec3...
{
    push_tri_verts(, , , tri_color);
}

void DebugRenderer::DrawCube(const glm::vec3& , const glm::vec3& cube_dimensions, unsigned  line_color)
{
    glm::vec3 [4] = // top quad 
    {
        // near left
        { .x - cube_dimensions.x * 0.5f, .y + cube_dimensions.y * 0.5f, poin...
        // near right
        { .x + cube_dimensions.x * 0.5f, .y + cube_dimensions.y * 0.5f, poin...
        // far left
        { .x - cube_dimensions.x * 0.5f, .y + cube_dimensions.y * 0.5f, poin...
        // far right
        { .x + cube_dimensions.x * 0.5f, .y + cube_dimensions.y * 0.5f, poin...
    };

    glm::vec3 [4] = // bottom quad 
    {
        // near left
        { .x - cube_dimensions.x * 0.5f, .y - cube_dimensions.y * 0.5f, poin...
        // near right
        { .x + cube_dimensions.x * 0.5f, .y - cube_dimensions.y * 0.5f, poin...
        // far left
        { .x - cube_dimensions.x * 0.5f, .y - cube_dimensions.y * 0.5f, poin...
        // far right
        { .x + cube_dimensions.x * 0.5f, .y - cube_dimensions.y * 0.5f, poin...
    };

    // near quad
    push_line_verts([0], [1], line_color); // top line
    push_line_verts([0], [1], line_color); // bottom line
    push_line_verts([0], [0], line_color); // left line
    push_line_verts([1], [1], line_color); // right line

    // far quad
    push_line_verts([2], [3], line_color); // top line
    push_line_verts([2], [3], line_color); // bottom line
    push_line_verts([2], [2], line_color); // left line
    push_line_verts([3], [3], line_color); // right line

    // edges
    push_line_verts([0], [2], line_color); // top left edge
    push_line_verts([0], [2], line_color); // bottom left edge
    push_line_verts([1], [3], line_color); // top right edge
    push_line_verts([1], [3], line_color); // bottom right edge
}

void DebugRenderer::DrawSphere(const glm::vec3& , float radius, unsigned  line_color)
{
    for (const auto& sphereLine : sg_sphere.lines)
    {
        const glm::vec3 startp (
            sphereLine.p0.x * radius + .x,
            sphereLine.p0.y * radius + .y,
            sphereLine.p0.z * radius + .z
        );
        const glm::vec3 endp (
            sphereLine.p1.x * radius + .x,
            sphereLine.p1.y * radius + .y,
            sphereLine.p1.z * radius + .z
        );
        push_line_verts(startp, endp, line_color);
    }
}